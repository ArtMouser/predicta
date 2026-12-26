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
    public class M2DCComponent : GH_Component
    {
        private static bool _initializationAttempted = false;
        private static Exception _initializationError = null;
        private static readonly LogManager _log = LogManager.Instance;
        private const string LOG_SOURCE = "M2DC";

        static M2DCComponent()
        {
            // Static constructor - runs once when class first loaded
            try
            {
                _log.Info(LOG_SOURCE, "=== M2DC Component Initializing ===");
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

        public M2DCComponent()
          : base("M2DC", "M2DC",
              "Model to Data Conversion - Extracts ML input features from Honeybee model",
              "Predicta", "02-Pipeline")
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
            pManager.AddTextParameter("Zone Data", "ZoneData",
                "Zone data as JSON strings (one per zone)",
                GH_ParamAccess.list);
            pManager.AddNumberParameter("Area", "Areas",
                "Floor area (m²) per zone",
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
                object hbModel = null;
                List<object> shades = new List<object>();
                List<object> context = new List<object>();
                double insulation = 0.05;
                int glazingType = 1;

                if (!DA.GetData(0, ref hbModel))
                {
                    _log.Warning(LOG_SOURCE, "No Honeybee model provided");
                    DA.SetDataList(2, _log.GetRecentLogs());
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
                    DA.SetDataList(2, _log.GetRecentLogs());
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

                Environment.SetEnvironmentVariable("PREDICTA_SOLVE_ID", solveId,
                    EnvironmentVariableTarget.Process);

                // Call Python M2DC
                _log.Debug(LOG_SOURCE, "Calling Python M2DC...");
                var pythonStart = DateTime.Now;
                
                using (Py.GIL())
                {
                    dynamic backend = PythonManager.GetBackend();
                    
                    // Call m2dc_only function
                    _log.Trace(LOG_SOURCE, "Calling m2dc_only...");
                    dynamic zonesData = backend.m2dc_only(
                        modelJson, shadesJson, contextJson,
                        insulation, glazingType
                    );
                    
                    var pythonTime = (DateTime.Now - pythonStart).TotalMilliseconds;
                    _log.Debug(LOG_SOURCE, $"Python M2DC execution complete in {pythonTime:F0}ms");
                    
                    // Extract zone data (Python now returns JSON strings)
                    List<string> zoneDataJsonList = new List<string>();
                    List<double> areaList = new List<double>();

                    foreach (var zoneJsonObj in zonesData)
                    {
                        // Python returns JSON strings, convert PyObject to string
                        string zoneJson = zoneJsonObj.ToString();
                        zoneDataJsonList.Add(zoneJson);
                        
                        // Parse JSON to extract area and other info for logging
                        try
                        {
                            var zoneData = JsonConvert.DeserializeObject<Dictionary<string, object>>(zoneJson);
                            
                            double area = Convert.ToDouble(zoneData["area"]);
                            areaList.Add(area);
                            
                            zoneCount++;
                            
                            // Log key zone parameters for debugging
                            double width = Convert.ToDouble(zoneData["width"]);
                            double length = Convert.ToDouble(zoneData["length"]);
                            double height = Convert.ToDouble(zoneData["height"]);
                            double n_adiab = Convert.ToDouble(zoneData["north_adiabatic"]);
                            double w_adiab = Convert.ToDouble(zoneData["west_adiabatic"]);
                            double s_adiab = Convert.ToDouble(zoneData["south_adiabatic"]);
                            double e_adiab = Convert.ToDouble(zoneData["east_adiabatic"]);
                            
                            _log.Debug(LOG_SOURCE, $"Zone {zoneCount}: {width:F2}×{length:F2}×{height:F2}m, Area={area:F2}m²");
                            _log.Trace(LOG_SOURCE, $"Zone {zoneCount} adiabatic: N={n_adiab:F0}, W={w_adiab:F0}, S={s_adiab:F0}, E={e_adiab:F0}");
                        }
                        catch (Exception ex)
                        {
                            _log.Warning(LOG_SOURCE, $"Failed to parse zone {zoneCount + 1} JSON: {ex.Message}");
                            areaList.Add(0.0);
                            zoneCount++;
                        }
                    }

                    string outHash = LogManager.ShortHash(string.Join("|", zoneDataJsonList));
                    _log.Info(LOG_SOURCE, $"✓ M2DC complete: {zoneCount} zones processed (out_hash={outHash})");

                    // Set outputs
                    DA.SetDataList(0, zoneDataJsonList);
                    DA.SetDataList(1, areaList);
                    DA.SetDataList(2, _log.GetRecentLogs());

                    // Success message
                    Message = $"{zoneCount} zone(s)";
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
            new Guid("B1C2D3E4-F5A6-4B5C-9D0E-1F2A3B4C5D6E");

        protected override Bitmap Icon
        {
            get
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    var resourceName = "Predicta.Icons.M2DC_Component_24x24.png";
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

