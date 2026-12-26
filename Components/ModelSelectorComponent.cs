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
    public class ModelSelectorComponent : GH_Component
    {
        private static bool _initializationAttempted = false;
        private static Exception _initializationError = null;
        private static readonly LogManager _log = LogManager.Instance;
        private const string LOG_SOURCE = "ModelSelector";

        static ModelSelectorComponent()
        {
            // Static constructor - runs once when class first loaded
            try
            {
                _log.Info(LOG_SOURCE, "=== Model Selector Component Initializing ===");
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

        public ModelSelectorComponent()
          : base("Model Selector", "MLSel",
              "Selects appropriate ML model type based on zone adiabatic parameters",
              "Predicta", "02-Pipeline")
        {
        }

        protected override void RegisterInputParams(GH_InputParamManager pManager)
        {
            pManager.AddTextParameter("Zone Data", "ZoneData",
                "Zone data as JSON strings from M2DC",
                GH_ParamAccess.list);
        }

        protected override void RegisterOutputParams(GH_OutputParamManager pManager)
        {
            pManager.AddTextParameter("ML Type", "ModelType",
                "ML model type identifier per zone",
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
                if (!DA.GetDataList(0, zoneDataJsonList) || zoneDataJsonList.Count == 0)
                {
                    _log.Warning(LOG_SOURCE, "No zone data provided");
                    DA.SetDataList(2, _log.GetRecentLogs());
                    return;
                }

                _log.Debug(LOG_SOURCE, $"Processing {zoneDataJsonList.Count} zones");
                string inHash = LogManager.ShortHash(string.Join("|", zoneDataJsonList));
                _log.Info(LOG_SOURCE, $"SolveInstance.inputs solve={solveId} hash={inHash} zones={zoneDataJsonList.Count}");

                Environment.SetEnvironmentVariable("PREDICTA_SOLVE_ID", solveId,
                    EnvironmentVariableTarget.Process);

                // Call Python model selector
                var pythonStart = DateTime.Now;
                
                using (Py.GIL())
                {
                    dynamic backend = PythonManager.GetBackend();
                    
                    List<string> mlTypes = new List<string>();
                    
                    int zoneIdx = 0;
                    foreach (var zoneDataJson in zoneDataJsonList)
                    {
                        zoneIdx++;
                        _log.Trace(LOG_SOURCE, $"Processing zone {zoneIdx}...");
                        
                        // Validate zone data parameters
                        try
                        {
                            var zoneData = JsonConvert.DeserializeObject<Dictionary<string, object>>(zoneDataJson);
                            double insulation = Convert.ToDouble(zoneData["insulation"]);
                            int glazingType = Convert.ToInt32(zoneData["glazing_type"]);
                            
                            // Check insulation range
                            if (insulation < 0.0 || insulation > 0.06)
                            {
                                _log.Warning(LOG_SOURCE, $"Zone {zoneIdx}: Insulation {insulation}m out of range [0, 0.06]");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {zoneIdx}: Insulation {insulation}m should be between 0 and 0.06 meters");
                            }
                            
                            // Check if insulation matches available models
                            double[] availableInsulation = { 0.0, 0.025, 0.05 };
                            bool exactMatch = availableInsulation.Any(x => Math.Abs(x - insulation) < 0.001);
                            if (!exactMatch)
                            {
                                double closest = availableInsulation.OrderBy(x => Math.Abs(x - insulation)).First();
                                _log.Warning(LOG_SOURCE, $"Zone {zoneIdx}: Insulation {insulation}m not available in models. Using closest: {closest}m");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {zoneIdx}: Insulation {insulation}m not in trained models (0, 0.025, 0.05). Using {closest}m");
                            }
                            
                            // Check glazing type
                            if (glazingType != 0 && glazingType != 1)
                            {
                                _log.Warning(LOG_SOURCE, $"Zone {zoneIdx}: Invalid glazing type: {glazingType}");
                                AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                                    $"Zone {zoneIdx}: Glazing type must be 0 (single) or 1 (double), got {glazingType}");
                            }
                        }
                        catch (Exception ex)
                        {
                            _log.Warning(LOG_SOURCE, $"Zone {zoneIdx}: Could not validate parameters: {ex.Message}");
                        }
                        
                        // Call Python function with JSON string (Python will parse it)
                        string mlType = backend.get_ml_type_from_zone_json(zoneDataJson).ToString();
                        mlTypes.Add(mlType);
                        
                        _log.Trace(LOG_SOURCE, $"Zone {zoneIdx} ML type: {mlType}");
                    }
                    
                    var pythonTime = (DateTime.Now - pythonStart).TotalMilliseconds;
                    _log.Debug(LOG_SOURCE, $"Model selection complete in {pythonTime:F0}ms");

                    zoneCount = mlTypes.Count;
                    string outHash = LogManager.ShortHash(string.Join("|", mlTypes));
                    _log.Info(LOG_SOURCE, $"✓ Selected models for {zoneCount} zones (out_hash={outHash})");

                    // Set outputs (ML types only - zone data flows separately)
                    DA.SetDataList(0, mlTypes);
                    DA.SetDataList(1, _log.GetRecentLogs());

                    // Success message
                    Message = $"{mlTypes.Count} zone(s)";
                    status = "OK";
                }
            }
            catch (PythonException ex)
            {
                _log.Error(LOG_SOURCE, "Python exception in SolveInstance", ex);
                AddRuntimeMessage(GH_RuntimeMessageLevel.Error, $"Python error: {ex.Message}");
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
            new Guid("C2D3E4F5-A6B7-4C5D-0E1F-2A3B4C5D6E7F");

        protected override Bitmap Icon
        {
            get
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    var resourceName = "Predicta.Icons.ModelSelector_Component_24x24.png";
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

