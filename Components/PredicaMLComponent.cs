using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using Grasshopper.Kernel;
using Grasshopper.Kernel.Types;
using Python.Runtime;
using Newtonsoft.Json;
using Predicta.PythonBridge;
using Predicta.Logging;

namespace Predicta.Components
{
    public class PredicaMLComponent : GH_Component
    {
        private static bool _initializationAttempted = false;
        private static Exception _initializationError = null;
        private static readonly LogManager _log = LogManager.Instance;
        private const string LOG_SOURCE = "MLComponent";

        static PredicaMLComponent()
        {
            // Static constructor - runs once when class first loaded
            try
            {
                _log.Info(LOG_SOURCE, "=== Predicta ML Plugin Initializing ===");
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

        public PredicaMLComponent()
          : base("Predicta ML", "PredML",
              "ML-based building performance prediction (EUI & TA) using GPU-accelerated PyTorch models",
              "Predicta", "01-Analysis")
        {
        }

        protected override void RegisterInputParams(GH_InputParamManager pManager)
        {
            pManager.AddGenericParameter("Model", "Model",
                "Honeybee Energy Model", GH_ParamAccess.item);
            pManager.AddGenericParameter("Shades", "Shades",
                "Honeybee Shades (optional)", GH_ParamAccess.list);
            pManager.AddGenericParameter("Context", "Context",
                "Context buildings as Honeybee Shades (optional)",
                GH_ParamAccess.list);
            pManager.AddNumberParameter("Insulation", "Insulation",
                "Insulation thickness in meters (0, 0.025, or 0.05)",
                GH_ParamAccess.item, 0.05);
            pManager.AddIntegerParameter("Glazing Type", "GlazingType",
                "0 = Single glazing, 1 = Double glazing",
                GH_ParamAccess.item, 1);

            pManager[1].Optional = true;
            pManager[2].Optional = true;
        }

        protected override void RegisterOutputParams(GH_OutputParamManager pManager)
        {
            pManager.AddNumberParameter("EUI", "EUI",
                "Energy Use Intensity (kWh/m²/year) per zone",
                GH_ParamAccess.list);
            pManager.AddNumberParameter("TA", "TA",
                "Thermal Autonomy (%) per zone",
                GH_ParamAccess.list);
            pManager.AddNumberParameter("Area", "Areas",
                "Floor area (m²) per zone",
                GH_ParamAccess.list);
            pManager.AddTextParameter("Logs", "Logs",
                "Recent log messages (controlled by LOG_LEVEL in config)",
                GH_ParamAccess.list);
        }

        protected override void SolveInstance(IGH_DataAccess DA)
        {
            string solveId = Guid.NewGuid().ToString("N").Substring(0, 8);
            string status = "FAIL";
            string outHash = "-";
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
                    DA.SetDataList(3, _log.GetRecentLogs());
                    return;
                }

                if (!_initializationAttempted)
                {
                    _log.Error(LOG_SOURCE, "Python not initialized");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                        "Python not initialized. Please restart Rhino.");
                    DA.SetDataList(3, _log.GetRecentLogs());
                    return;
                }

                // Get inputs
                object hbModel = null;
                List<object> shades = new List<object>();
                List<object> context = new List<object>();
                double insulation = 0.05;  // Default to 0.05m (matches available models: 0, 0.025, 0.05)
                int glazingType = 1;

                if (!DA.GetData(0, ref hbModel))
                {
                    _log.Warning(LOG_SOURCE, "No Honeybee model provided");
                    DA.SetDataList(3, _log.GetRecentLogs());
                    return;
                }
                
                DA.GetDataList(1, shades);
                DA.GetDataList(2, context);
                DA.GetData(3, ref insulation);
                DA.GetData(4, ref glazingType);

                _log.Debug(LOG_SOURCE, $"Inputs: Model={hbModel?.GetType().Name}, Shades={shades.Count}, Context={context.Count}, Ins={insulation}m, Glz={glazingType}");

                // Validate inputs
                if (insulation < 0.0 || insulation > 0.06)
                {
                    _log.Warning(LOG_SOURCE, $"Insulation {insulation}m out of range [0, 0.06]");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                        "Insulation should be between 0 and 0.06 meters");
                }
                
                // Check if insulation matches available models
                double[] availableInsulation = { 0.0, 0.025, 0.05 };
                bool exactMatch = availableInsulation.Any(x => Math.Abs(x - insulation) < 0.001);
                if (!exactMatch)
                {
                    double closest = availableInsulation.OrderBy(x => Math.Abs(x - insulation)).First();
                    _log.Warning(LOG_SOURCE, $"Insulation {insulation}m not available in models. Using closest: {closest}m");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Warning,
                        $"Insulation {insulation}m not in trained models (0, 0.025, 0.05). Using {closest}m");
                }

                if (glazingType != 0 && glazingType != 1)
                {
                    _log.Error(LOG_SOURCE, $"Invalid glazing type: {glazingType}");
                    AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                        "Glazing type must be 0 (single) or 1 (double)");
                    DA.SetDataList(3, _log.GetRecentLogs());
                    return;
                }

                // Serialize Honeybee objects
                _log.Debug(LOG_SOURCE, "Serializing Honeybee objects...");
                var serializeStart = DateTime.Now;
                
                string modelJson = SerializeHoneybeeObject(hbModel);
                string shadesJson = SerializeHoneybeeList(shades);
                string contextJson = SerializeHoneybeeList(context);
                
                var serializeTime = (DateTime.Now - serializeStart).TotalMilliseconds;
                _log.Debug(LOG_SOURCE, $"Serialization complete in {serializeTime:F0}ms");

                string inHash = LogManager.ShortHash(
                    (modelJson ?? string.Empty) + "|" + (shadesJson ?? string.Empty) + "|" +
                    (contextJson ?? string.Empty) + "|" +
                    insulation.ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "|" +
                    glazingType.ToString(System.Globalization.CultureInfo.InvariantCulture));
                _log.Info(LOG_SOURCE, $"SolveInstance.inputs solve={solveId} hash={inHash} shades={shades.Count} context={context.Count} ins={insulation}m glz={glazingType}");

                // Propagate solve id to Python so backend trace lines correlate with this solve
                Environment.SetEnvironmentVariable("PREDICTA_SOLVE_ID", solveId,
                    EnvironmentVariableTarget.Process);

                // Get models directory
                string modelsDir = PythonManager.GetModelsDirectory();
                _log.Trace(LOG_SOURCE, $"Models directory: {modelsDir}");

                // Call Python backend
                _log.Debug(LOG_SOURCE, "Calling Python backend...");
                var pythonStart = DateTime.Now;
                
                using (Py.GIL())
                {
                    dynamic backend = PythonManager.GetBackend();
                    
                    // Capture Python's stdout to get detailed logs
                    dynamic sys = Py.Import("sys");
                    dynamic io = Py.Import("io");
                    dynamic stringIO = io.StringIO();
                    var oldStdout = sys.stdout;
                    sys.stdout = stringIO;

                    dynamic results;
                    try
                    {
                        _log.Trace(LOG_SOURCE, "Calling process_and_predict...");
                        results = backend.process_and_predict(
                            modelJson, shadesJson, contextJson,
                            insulation, glazingType, modelsDir
                        );
                    }
                    finally
                    {
                        // ALWAYS restore stdout - if this runs only on success,
                        // a Python exception leaves sys.stdout pointing at the
                        // dead StringIO and all later Python output vanishes.
                        sys.stdout = oldStdout;
                        string pythonOutput = stringIO.getvalue().ToString();
                        if (!string.IsNullOrWhiteSpace(pythonOutput))
                        {
                            var lines = pythonOutput.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                            foreach (var line in lines)
                            {
                                _log.Debug("Python", line);
                            }
                        }
                    }
                    
                    var pythonTime = (DateTime.Now - pythonStart).TotalMilliseconds;
                    _log.Debug(LOG_SOURCE, $"Python execution complete in {pythonTime:F0}ms");
                    
                    // Check result count
                    int resultCount = 0;
                    foreach (var _ in results) resultCount++;
                    _log.Info(LOG_SOURCE, $"Received {resultCount} results from Python");
                    
                    // Extract results
                    List<double> euiList = new List<double>();
                    List<double> taList = new List<double>();
                    List<double> areaList = new List<double>();
                    int failedZones = 0;
                    string firstZoneError = null;

                    foreach (var result in results)
                    {
                        double eui = Convert.ToDouble(result["eui"]);
                        double ta = Convert.ToDouble(result["ta"]);
                        double area = Convert.ToDouble(result["area"]);

                        // Per-zone error reported by the Python backend
                        // (empty string when the zone predicted successfully)
                        string zoneError = "";
                        try { zoneError = result.get("error", "").ToString(); } catch { }

                        euiList.Add(eui);
                        taList.Add(ta);
                        areaList.Add(area);

                        zoneCount++;
                        if (!string.IsNullOrEmpty(zoneError))
                        {
                            failedZones++;
                            if (firstZoneError == null) firstZoneError = zoneError;
                            _log.Error(LOG_SOURCE, $"Zone {zoneCount} FAILED: {zoneError}");
                        }
                        else
                        {
                            _log.Trace(LOG_SOURCE, $"Zone {zoneCount}: EUI={eui:F2}, TA={ta:F2}%, Area={area:F2}m²");
                        }
                    }

                    if (failedZones > 0)
                    {
                        string friendly = PythonManager.DescribePythonError(firstZoneError);
                        AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                            $"{failedZones} of {zoneCount} zone(s) failed to predict - " +
                            $"EUI/TA are NaN for those zones. First error: {friendly}");
                    }

                    var outSb = new System.Text.StringBuilder();
                    for (int i = 0; i < euiList.Count; i++)
                    {
                        outSb.Append(euiList[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(';');
                        outSb.Append(taList[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(';');
                        outSb.Append(areaList[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append('|');
                    }
                    outHash = LogManager.ShortHash(outSb.ToString());

                    if (failedZones > 0)
                        _log.Warning(LOG_SOURCE, $"Prediction finished with errors: {failedZones}/{zoneCount} zones failed (out_hash={outHash})");
                    else
                        _log.Info(LOG_SOURCE, $"✓ Prediction complete: {zoneCount} zones processed (out_hash={outHash})");

                    // Set outputs
                    DA.SetDataList(0, euiList);
                    DA.SetDataList(1, taList);
                    DA.SetDataList(2, areaList);
                    DA.SetDataList(3, _log.GetRecentLogs());

                    // Canvas message reflects failures instead of claiming success
                    Message = failedZones > 0
                        ? $"{failedZones}/{zoneCount} FAILED"
                        : $"{zoneCount} zone(s)";
                    status = failedZones > 0 ? "PARTIAL" : "OK";
                }
            }
            catch (PythonException ex)
            {
                _log.Error(LOG_SOURCE, "Python exception in SolveInstance", ex);
                AddRuntimeMessage(GH_RuntimeMessageLevel.Error,
                    $"Python error: {PythonManager.DescribePythonError(ex.Message)}");
                Message = "FAILED";
                DA.SetDataList(3, _log.GetRecentLogs());
            }
            catch (Exception ex)
            {
                _log.Error(LOG_SOURCE, "Exception in SolveInstance", ex);
                AddRuntimeMessage(GH_RuntimeMessageLevel.Error, $"Error: {ex.Message}");
                DA.SetDataList(3, _log.GetRecentLogs());
            }
            finally
            {
                _log.Info(LOG_SOURCE, $"SolveInstance.exit solve={solveId} status={status} zones={zoneCount} out_hash={outHash}");
            }
        }

        private string SerializeHoneybeeObject(object obj)
        {
            try
            {
                // Extract actual object from GH wrapper
                if (obj is GH_ObjectWrapper wrapper)
                    obj = wrapper.Value;

                _log.Trace(LOG_SOURCE, $"Serializing object type: {obj.GetType().FullName}");

                // Check if it's an IronPython object (from Grasshopper's Python)
                if (obj.GetType().Namespace != null && obj.GetType().Namespace.StartsWith("IronPython"))
                {
                    _log.Debug(LOG_SOURCE, "Detected IronPython object, using dynamic serialization");
                    
                    // Use dynamic to call to_dict() on IronPython object
                    dynamic dynObj = obj;
                    try
                    {
                        var dict = dynObj.to_dict();
                        return JsonConvert.SerializeObject(dict);
                    }
                    catch
                    {
                        // If to_dict() fails, try accessing __dict__ directly
                        var dictAttr = dynObj.__dict__;
                        return JsonConvert.SerializeObject(dictAttr);
                    }
                }

                // Try standard .NET reflection for CPython objects
                var toDictMethod = obj.GetType().GetMethod("to_dict");
                if (toDictMethod != null)
                {
                    var dict = toDictMethod.Invoke(obj, null);
                    return JsonConvert.SerializeObject(dict);
                }

                // Fallback: try to serialize directly
                _log.Warning(LOG_SOURCE, "No to_dict() method found, serializing object directly");
                return JsonConvert.SerializeObject(obj);
            }
            catch (Exception ex)
            {
                _log.Error(LOG_SOURCE, "Failed to serialize Honeybee object", ex);
                throw new Exception($"Failed to serialize Honeybee object: {ex.Message}", ex);
            }
        }

        private string SerializeHoneybeeList(List<object> objects)
        {
            if (objects == null || objects.Count == 0)
                return "[]";

            try
            {
                var dictList = new List<object>();
                foreach (var obj in objects)
                {
                    if (obj == null) continue;

                    object actualObj = obj;
                    if (obj is GH_ObjectWrapper wrapper)
                        actualObj = wrapper.Value;

                    // Handle IronPython objects
                    if (actualObj.GetType().Namespace != null && actualObj.GetType().Namespace.StartsWith("IronPython"))
                    {
                        dynamic dynObj = actualObj;
                        try
                        {
                            var dict = dynObj.to_dict();
                            dictList.Add(dict);
                        }
                        catch
                        {
                            // If to_dict() fails, add the object as-is
                            dictList.Add(actualObj);
                        }
                    }
                    else
                    {
                        // Standard reflection for .NET objects
                        var toDictMethod = actualObj.GetType().GetMethod("to_dict");
                        if (toDictMethod != null)
                        {
                            var dict = toDictMethod.Invoke(actualObj, null);
                            dictList.Add(dict);
                        }
                        else
                        {
                            dictList.Add(actualObj);
                        }
                    }
                }
                return JsonConvert.SerializeObject(dictList);
            }
            catch (Exception ex)
            {
                _log.Error(LOG_SOURCE, "Failed to serialize Honeybee list", ex);
                throw new Exception($"Failed to serialize Honeybee list: {ex.Message}", ex);
            }
        }

        public override Guid ComponentGuid =>
            new Guid("A1B2C3D4-E5F6-4A5B-8C9D-0E1F2A3B4C5D");

        protected override Bitmap Icon
        {
            get
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    var resourceName = "Predicta.Icons.Predicta_Component_24x24.png";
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

        public override GH_Exposure Exposure => GH_Exposure.primary;
    }
}

