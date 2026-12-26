using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using Grasshopper.Kernel;
using Python.Runtime;
using Newtonsoft.Json;
using Predicta.PythonBridge;
using Predicta.Logging;

namespace Predicta.Components
{
    public class MLPredictionComponent : GH_Component
    {
        private static bool _initializationAttempted = false;
        private static Exception _initializationError = null;
        private static readonly LogManager _log = LogManager.Instance;
        private const string LOG_SOURCE = "MLPrediction";

        static MLPredictionComponent()
        {
            // Static constructor - runs once when class first loaded
            try
            {
                _log.Info(LOG_SOURCE, "=== ML Prediction Component Initializing ===");
                PythonManager.Initialize();
                _initializationAttempted = true;
                _log.Info(LOG_SOURCE, "✓ Initialization complete");
            }
            catch (Exception ex)
            {
                _initializationError = ex;
                _initializationAttempted = true;
                _log.Error(LOG_SOURCE, "Initialization failed", ex);
            }
        }

        public MLPredictionComponent()
          : base("ML Prediction", "MLPred",
              "Predict EUI and TA using GPU-accelerated PyTorch models",
              "Predicta", "02-Pipeline")
        {
        }

        protected override void RegisterInputParams(GH_InputParamManager pManager)
        {
            pManager.AddTextParameter("Zone Data", "ZoneData",
                "Zone data as JSON strings from M2DC",
                GH_ParamAccess.list);
            pManager.AddTextParameter("ML Type", "ModelType",
                "ML model type identifier per zone",
                GH_ParamAccess.list);
        }

        protected override void RegisterOutputParams(GH_OutputParamManager pManager)
        {
            pManager.AddNumberParameter("EUI", "EUI",
                "Energy Use Intensity (kWh/m²/year) per zone",
                GH_ParamAccess.list);
            pManager.AddNumberParameter("TA", "TA",
                "Thermal Autonomy (%) per zone",
                GH_ParamAccess.list);
            pManager.AddTextParameter("Logs", "Logs",
                "Recent log messages",
                GH_ParamAccess.list);
        }

        protected override void SolveInstance(IGH_DataAccess DA)
        {
            string solveId = Guid.NewGuid().ToString("N").Substring(0, 8);
            string status = "FAIL";
            int zoneCount = 0;
            _log.Info(LOG_SOURCE, $"SolveInstance.enter solve={solveId} iteration={DA.Iteration}");

            try
            {
                // Check initialization
                if (_initializationError != null)
                {
                    _log.Error(LOG_SOURCE, "Cannot proceed - initialization error", _initializationError);
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                        $"Python initialization failed: {_initializationError.Message}");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }

                if (!_initializationAttempted)
                {
                    _log.Error(LOG_SOURCE, "Python not initialized");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                        "Python not initialized. Please restart Rhino.");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }

                // Get inputs
                List<string> zoneDataJsonList = new List<string>();
                List<string> mlTypes = new List<string>();
                
                if (!DA.GetDataList(0, zoneDataJsonList) || zoneDataJsonList.Count == 0)
                {
                    _log.Warning(LOG_SOURCE, "No zone data provided");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }
                
                if (!DA.GetDataList(1, mlTypes) || mlTypes.Count == 0)
                {
                    _log.Warning(LOG_SOURCE, "No ML types provided");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }
                
                if (zoneDataJsonList.Count != mlTypes.Count)
                {
                    _log.Error(LOG_SOURCE, $"Zone data count ({zoneDataJsonList.Count}) != ML type count ({mlTypes.Count})");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                        "Number of zone data items must match number of ML types");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }

                _log.Debug(LOG_SOURCE, $"Processing {zoneDataJsonList.Count} zones");
                string inHash = LogManager.ShortHash(
                    string.Join("|", zoneDataJsonList) + "||" + string.Join(",", mlTypes));
                _log.Info(LOG_SOURCE, $"SolveInstance.inputs solve={solveId} hash={inHash} zones={zoneDataJsonList.Count}");

                Environment.SetEnvironmentVariable("PREDICTA_SOLVE_ID", solveId,
                    EnvironmentVariableTarget.Process);

                // Get models directory
                string modelsDir = PythonManager.GetModelsDirectory();
                _log.Trace(LOG_SOURCE, $"Models directory: {modelsDir}");

                // Call Python prediction
                var pythonStart = DateTime.Now;
                
                using (Py.GIL())
                {
                    dynamic backend = PythonManager.GetBackend();
                    
                    // Initialize ModelManager if needed
                    dynamic manager = backend.get_model_manager();
                    if (!manager.is_initialized())
                    {
                        _log.Info(LOG_SOURCE, "Initializing ModelManager...");
                        manager.initialize(modelsDir);
                        string device = manager.get_device().ToString();
                        _log.Info(LOG_SOURCE, $"ModelManager initialized with device: {device}");
                    }
                    
                    List<double> euiList = new List<double>();
                    List<double> taList = new List<double>();
                    
                    for (int i = 0; i < zoneDataJsonList.Count; i++)
                    {
                        string zoneDataJson = zoneDataJsonList[i];
                        string mlType = mlTypes[i];
                        
                        _log.Trace(LOG_SOURCE, $"Zone {i+1}/{zoneDataJsonList.Count}: ml_type={mlType}");
                        
                        // Validate zone data parameters
                        try
                        {
                            var zoneData = JsonConvert.DeserializeObject<Dictionary<string, object>>(zoneDataJson);
                            double insulation = Convert.ToDouble(zoneData["insulation"]);
                            int glazingType = Convert.ToInt32(zoneData["glazing_type"]);
                            
                            // Check insulation range
                            if (insulation < 0.0 || insulation > 0.06)
                            {
                                _log.Warning(LOG_SOURCE, $"Zone {i+1}: Insulation {insulation}m out of range [0, 0.06]");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {i+1}: Insulation {insulation}m should be between 0 and 0.06 meters");
                            }
                            
                            // Check if insulation matches available models
                            double[] availableInsulation = { 0.0, 0.025, 0.05 };
                            bool exactMatch = availableInsulation.Any(x => Math.Abs(x - insulation) < 0.001);
                            if (!exactMatch)
                            {
                                double closest = availableInsulation.OrderBy(x => Math.Abs(x - insulation)).First();
                                _log.Warning(LOG_SOURCE, $"Zone {i+1}: Insulation {insulation}m not available in models. Using closest: {closest}m");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {i+1}: Insulation {insulation}m not in trained models (0, 0.025, 0.05). Using {closest}m");
                            }
                            
                            // Check glazing type
                            if (glazingType != 0 && glazingType != 1)
                            {
                                _log.Warning(LOG_SOURCE, $"Zone {i+1}: Invalid glazing type: {glazingType}");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {i+1}: Glazing type must be 0 (single) or 1 (double), got {glazingType}");
                            }
                        }
                        catch (Exception ex)
                        {
                            _log.Warning(LOG_SOURCE, $"Zone {i+1}: Could not validate parameters: {ex.Message}");
                        }
                        
                        // Call prediction with JSON string (Python will parse it)
                        dynamic results = backend.predict_zone_json(zoneDataJson, mlType, modelsDir);
                        
                        double eui = Convert.ToDouble(results["eui"]);
                        double ta = Convert.ToDouble(results["ta"]);
                        
                        euiList.Add(eui);
                        taList.Add(ta);
                        
                        _log.Trace(LOG_SOURCE, $"Zone {i+1}: EUI={eui:F2}, TA={ta:F2}%");
                    }
                    
                    var pythonTime = (DateTime.Now - pythonStart).TotalMilliseconds;
                    _log.Debug(LOG_SOURCE, $"Prediction complete in {pythonTime:F0}ms");

                    zoneCount = euiList.Count;
                    var outSb = new System.Text.StringBuilder();
                    for (int i = 0; i < zoneCount; i++)
                    {
                        outSb.Append(euiList[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(';');
                        outSb.Append(taList[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append('|');
                    }
                    string outHash = LogManager.ShortHash(outSb.ToString());
                    _log.Info(LOG_SOURCE, $"✓ Predictions complete: {zoneCount} zones (out_hash={outHash})");

                    // Set outputs
                    DA.SetDataList(0, euiList);
                    DA.SetDataList(1, taList);
                    DA.SetDataList(2, _log.GetRecentLogs());

                    // Success message
                    Message = $"{euiList.Count} zone(s)";
                    status = "OK";
                }
            }
            catch (PythonException ex)
            {
                _log.Error(LOG_SOURCE, "Python exception in SolveInstance", ex);
                AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                    $"Python error: {PythonManager.DescribePythonError(ex.Message)}");
                Message = "FAILED";
                DA.SetDataList(2, _log.GetRecentLogs());
            }
            catch (Exception ex)
            {
                _log.Error(LOG_SOURCE, "Exception in SolveInstance", ex);
                AddRuntimeMessage(GH_RuntimeMessageLevel.Error, $"Error: {ex.Message}");
                DA.SetDataList(2, _log.GetRecentLogs());
            }
            finally
            {
                _log.Info(LOG_SOURCE, $"SolveInstance.exit solve={solveId} status={status} zones={zoneCount}");
            }
        }

        public override Guid ComponentGuid =>
            new Guid("D3E4F5A6-B7C8-4D5E-1F2A-3B4C5D6E7F8A");

        protected override Bitmap Icon
        {
            get
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    var resourceName = "Predicta.Icons.MLPrediction_Component_24x24.png";
                    using (Stream stream = assembly.GetManifestResourceStream(resourceName))
                    {
                        if (stream != null)
                            return new Bitmap(stream);
                    }
                }
                catch { }
                return null;
            }
        }

        public override GH_Exposure Exposure => GH_Exposure.secondary;
    }
}

