using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Linq;
using Python.Runtime;
using Predicta.Logging;
using Microsoft.Win32;

namespace Predicta.PythonBridge
{
    public static class PythonManager
    {
        private static bool _initialized = false;
        private static dynamic _predictaBackend;
        private static string _modelsDirectory;
        private static string _pythonBackendPath;
        private static readonly object _lock = new object();
        private static readonly LogManager _log = LogManager.Instance;
        private const string LOG_SOURCE = "PythonManager";
        private static string _pythonDllPath = null;
        // Thread state handle returned by PythonEngine.BeginAllowThreads().
        // Kept so the implicit init-time GIL stays released for the lifetime
        // of the process, allowing worker threads (e.g. Wallacei solver) to
        // enter Py.GIL() blocks from any .NET thread.
        private static IntPtr _mainThreadState = IntPtr.Zero;

        // Static constructor - runs BEFORE any other code in this class
        static PythonManager()
        {
            try
            {
                // Pre-configure Python.NET BEFORE it tries to initialize
                // Set environment variable that pythonnet looks for
                _pythonDllPath = FindPythonDll();
                if (_pythonDllPath != null)
                {
                    string pythonHome = Path.GetDirectoryName(_pythonDllPath);
                    Environment.SetEnvironmentVariable("PYTHONHOME", pythonHome, EnvironmentVariableTarget.Process);
                    Environment.SetEnvironmentVariable("PYTHONNET_PYDLL", _pythonDllPath, EnvironmentVariableTarget.Process);
                }
            }
            catch
            {
                // Errors will be reported in Initialize()
            }
        }

        public static void Initialize()
        {
            lock (_lock)
            {
                if (_initialized)
                {
                    _log.Debug(LOG_SOURCE, "Already initialized, skipping");
                    return;
                }

                try
                {
                    _log.Info(LOG_SOURCE, "Initializing Python.NET...");
                    
                    // Check if Python DLL was found in static constructor
                    if (_pythonDllPath == null)
                    {
                        _log.Error(LOG_SOURCE, "Python DLL not found");
                        throw new Exception(
                            "Python environment not found!\n\n" +
                            "Please install the Predicta Python environment:\n" +
                            "1. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html\n" +
                            "2. Run the installer in the Predicta package\n\n" +
                            "Or set PREDICTA_PYTHON environment variable to point to python DLL (e.g., python312.dll)"
                        );
                    }

                    _log.Info(LOG_SOURCE, $"Using Python DLL: {_pythonDllPath}");

                    // Verify (and if needed, repair) the environment BEFORE the
                    // embedded engine loads numpy/torch. Once loaded, a broken
                    // native extension cannot be fixed without restarting Rhino.
                    VerifyAndRepairEnvironment();

                    // Initialize PythonEngine (environment variables already set in static constructor)
                    _log.Debug(LOG_SOURCE, "Initializing PythonEngine...");
                    PythonEngine.Initialize();
                    _log.Info(LOG_SOURCE, "✓ PythonEngine initialized");

                    // Release the init-time GIL so other .NET threads can acquire it
                    // via Py.GIL(). Without this, any thread other than the one that
                    // called Initialize() deadlocks on PyGILState_Ensure.
                    _mainThreadState = PythonEngine.BeginAllowThreads();
                    _log.Debug(LOG_SOURCE, "GIL released for cross-thread access");

                    // Extract models from embedded resources
                    _log.Debug(LOG_SOURCE, "Extracting embedded models...");
                    _modelsDirectory = ExtractModels();
                    _log.Info(LOG_SOURCE, $"✓ Models extracted to: {_modelsDirectory}");

                    // Extract Python backend scripts
                    _log.Debug(LOG_SOURCE, "Extracting Python backend scripts...");
                    _pythonBackendPath = ExtractPythonBackend();
                    _log.Info(LOG_SOURCE, $"✓ Python backend extracted to: {_pythonBackendPath}");

                    // Propagate the configured log file path to Python so both layers
                    // write to the same file. When unset, Python performs no file logging.
                    string logFilePath = _log.GetLogFilePath();
                    Environment.SetEnvironmentVariable(
                        "PREDICTA_LOG_FILE",
                        logFilePath,
                        EnvironmentVariableTarget.Process);
                    _log.Debug(LOG_SOURCE, $"PREDICTA_LOG_FILE set to: {logFilePath ?? "<not set>"}");

                    // Import backend and pre-load models
                    _log.Debug(LOG_SOURCE, "Importing Python backend module...");
                    using (Py.GIL())
                    {
                        dynamic sys = Py.Import("sys");
                        sys.path.insert(0, _pythonBackendPath);

                        _predictaBackend = Py.Import("predicta_backend");
                        _log.Info(LOG_SOURCE, "✓ predicta_backend module imported");

                        // In-engine sanity check: torch<->numpy round trip.
                        // Model loading succeeds even when this is broken, so
                        // check explicitly and fail with an actionable message.
                        dynamic envInfo = _predictaBackend.verify_environment();
                        bool envOk = (bool)envInfo["ok"];
                        if (!envOk)
                        {
                            string envError = envInfo["error"].ToString();
                            _log.Error(LOG_SOURCE, $"Python environment check failed: {envError}");
                            throw new Exception(DescribePythonError(envError));
                        }
                        _log.Info(LOG_SOURCE,
                            $"✓ Environment check passed (numpy={envInfo["numpy_version"]}, torch={envInfo["torch_version"]})");

                        // Pre-load all models (happens ONCE)
                        _log.Info(LOG_SOURCE, "Pre-loading PyTorch models...");
                        _predictaBackend.get_model_manager().initialize(_modelsDirectory);
                        _log.Info(LOG_SOURCE, "✓ Models loaded successfully");
                    }

                    _initialized = true;
                    _log.Info(LOG_SOURCE, "=== Python initialization complete ===");
                }
                catch (Exception ex)
                {
                    _log.Error(LOG_SOURCE, "Failed to initialize Python environment", ex);
                    throw new Exception($"Failed to initialize Python environment: {ex.Message}", ex);
                }
            }
        }

        private static string FindPythonDll()
        {
            _log.Info(LOG_SOURCE, "=== Auto-discovering Python installations ===");
            
            // 1. Check config file (highest priority - user explicit choice)
            string configPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "Predicta", "config.txt");

            _log.Trace(LOG_SOURCE, $"Checking config file: {configPath}");
            if (File.Exists(configPath))
            {
                try
                {
                    var lines = File.ReadAllLines(configPath);
                    foreach (var line in lines)
                    {
                        if (line.StartsWith("PYTHON_DLL="))
                        {
                            string pythonPath = line.Substring(11).Trim();
                            _log.Debug(LOG_SOURCE, $"Found PYTHON_DLL in config: {pythonPath}");
                            if (File.Exists(pythonPath))
                            {
                                _log.Info(LOG_SOURCE, $"✓ Using Python from config: {pythonPath}");
                                return pythonPath;
                            }
                            _log.Warning(LOG_SOURCE, $"Python path in config not found: {pythonPath}");
                        }
                    }
                }
                catch { }
            }

            // 2. Check environment variable
            _log.Trace(LOG_SOURCE, "Checking PREDICTA_PYTHON environment variable");
            string envPath = Environment.GetEnvironmentVariable("PREDICTA_PYTHON");
            if (!string.IsNullOrEmpty(envPath))
            {
                _log.Debug(LOG_SOURCE, $"PREDICTA_PYTHON env var: {envPath}");
                if (File.Exists(envPath))
                {
                    _log.Info(LOG_SOURCE, $"✓ Using Python from env var: {envPath}");
                    return envPath;
                }
                _log.Warning(LOG_SOURCE, $"Python path in env var not found: {envPath}");
            }

            // 3. Search ALL Conda/Miniconda installations and environments
            _log.Info(LOG_SOURCE, "Searching for Conda/Miniconda installations...");
            string condaResult = FindPythonInConda();
            if (condaResult != null)
            {
                return condaResult;
            }

            // 4. Search standard Python installations
            _log.Info(LOG_SOURCE, "Searching standard Python installations...");
            string standardResult = FindPythonStandard();
            if (standardResult != null)
            {
                return standardResult;
            }

            // 5. Search Windows Registry
            _log.Info(LOG_SOURCE, "Searching Windows Registry...");
            string registryResult = FindPythonFromRegistry();
            if (registryResult != null)
            {
                return registryResult;
            }

            // 6. Search PATH environment variable
            _log.Info(LOG_SOURCE, "Searching PATH environment variable...");
            string pathResult = FindPythonFromPath();
            if (pathResult != null)
            {
                return pathResult;
            }

            _log.Error(LOG_SOURCE, "Python installation with required packages not found");
            _log.Info(LOG_SOURCE, "Searched: Config, Env Var, Conda, Standard paths, Registry, PATH");
            _log.Info(LOG_SOURCE, "Required: Python 3.7+ with PyTorch and Honeybee/Ladybug");
            return null;
        }

        /// <summary>
        /// Search for Python in Conda/Miniconda installations
        /// </summary>
        private static string FindPythonInConda()
        {
            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            
            var condaBasePaths = new List<string>
            {
                Path.Combine(userProfile, "miniconda3"),
                Path.Combine(userProfile, "anaconda3"),
                Path.Combine(userProfile, "Miniconda3"),
                Path.Combine(userProfile, "Anaconda3"),
                @"C:\ProgramData\Miniconda3",
                @"C:\ProgramData\Anaconda3",
                @"C:\tools\miniconda3",  // Chocolatey
                @"C:\tools\Anaconda3",
            };

            List<string> foundEnvironments = new List<string>();

            foreach (var basePath in condaBasePaths)
            {
                if (!Directory.Exists(basePath))
                    continue;

                _log.Debug(LOG_SOURCE, $"Found Conda installation: {basePath}");

                // Check "predicta" environment first (highest priority)
                string predictaEnvPath = Path.Combine(basePath, "envs", "predicta");
                if (Directory.Exists(predictaEnvPath))
                {
                    var predictaDll = FindPythonDllInDirectory(predictaEnvPath);
                    if (predictaDll != null)
                    {
                        _log.Info(LOG_SOURCE, $"✓ Found 'predicta' environment: {predictaDll}");
                        return predictaDll;
                    }
                }

                // Search all environments
                string envsPath = Path.Combine(basePath, "envs");
                if (Directory.Exists(envsPath))
                {
                    try
                    {
                        var envDirs = Directory.GetDirectories(envsPath);
                        foreach (var envDir in envDirs)
                        {
                            string envName = Path.GetFileName(envDir);
                            var envDll = FindPythonDllInDirectory(envDir);
                            
                            if (envDll != null)
                            {
                                // FindPythonDllInDirectory already verified packages, so envDll is good
                                _log.Info(LOG_SOURCE, $"✓ Found suitable environment '{envName}' with PyTorch + Honeybee: {envDll}");
                                return envDll;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        _log.Warning(LOG_SOURCE, $"Error searching environments in {basePath}: {ex.Message}");
                    }
                }

                // Check base environment
                var baseDll = FindPythonDllInDirectory(basePath);
                if (baseDll != null)
                {
                    _log.Debug(LOG_SOURCE, $"Found Python in base environment");
                    foundEnvironments.Add(baseDll);
                }
            }

            // Return first found environment as fallback
            if (foundEnvironments.Count > 0)
            {
                _log.Info(LOG_SOURCE, $"✓ Using Conda environment (no packages verified): {foundEnvironments[0]}");
                _log.Warning(LOG_SOURCE, "Note: Required packages (PyTorch, Honeybee) may not be installed");
                return foundEnvironments[0];
            }

            return null;
        }

        /// <summary>
        /// Search standard Python installations (Python 3.7+)
        /// </summary>
        private static string FindPythonStandard()
        {
            _log.Debug(LOG_SOURCE, "Checking standard Python installations...");
            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            
            var searchPaths = new List<string>
            {
                Path.Combine(userProfile, "AppData", "Local", "Programs", "Python"),
                @"C:\Python*",
                @"C:\Program Files\Python*",
                @"C:\Program Files (x86)\Python*",
                Path.Combine(userProfile, ".pyenv", "pyenv-win", "versions"),
            };

            foreach (var searchPath in searchPaths)
            {
                try
                {
                    string directory = Path.GetDirectoryName(searchPath);
                    string pattern = Path.GetFileName(searchPath);
                    
                    if (pattern.Contains("*"))
                    {
                        // Wildcard search
                        if (!Directory.Exists(directory))
                            continue;
                            
                        var dirs = Directory.GetDirectories(directory, pattern);
                        foreach (var dir in dirs)
                        {
                            var pythonDll = FindPythonDllInDirectory(dir);
                            if (pythonDll != null)
                                return pythonDll;
                        }
                    }
                    else
                    {
                        // Direct path
                        if (Directory.Exists(searchPath))
                        {
                            var dirs = Directory.GetDirectories(searchPath);
                            foreach (var dir in dirs)
                            {
                                var pythonDll = FindPythonDllInDirectory(dir);
                                if (pythonDll != null)
                                    return pythonDll;
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                    _log.Trace(LOG_SOURCE, $"Error searching {searchPath}: {ex.Message}");
                }
            }

            _log.Debug(LOG_SOURCE, "No compatible standard Python installation found");
            return null;
        }

        /// <summary>
        /// Find Python from Windows Registry (Python 3.7+)
        /// </summary>
        private static string FindPythonFromRegistry()
        {
            _log.Debug(LOG_SOURCE, "Checking Windows Registry...");

            try
            {
                // Check CurrentUser registry
                var pythonDll = SearchRegistryForPython(Registry.CurrentUser, "CurrentUser");
                if (pythonDll != null)
                    return pythonDll;

                // Check LocalMachine registry
                pythonDll = SearchRegistryForPython(Registry.LocalMachine, "LocalMachine");
                if (pythonDll != null)
                    return pythonDll;
            }
            catch (Exception ex)
            {
                _log.Debug(LOG_SOURCE, $"Registry search error: {ex.Message}");
            }

            _log.Debug(LOG_SOURCE, "No compatible Python found in registry");
            return null;
        }

        /// <summary>
        /// Search a registry hive for Python installations
        /// </summary>
        private static string SearchRegistryForPython(RegistryKey hive, string hiveName)
        {
            try
            {
                using (var pythonKey = hive.OpenSubKey(@"Software\Python\PythonCore"))
                {
                    if (pythonKey == null)
                        return null;

                    var versionKeys = pythonKey.GetSubKeyNames();
                    foreach (var versionStr in versionKeys)
                    {
                        try
                        {
                            // Parse version (e.g., "3.9", "3.12")
                            var parts = versionStr.Split('.');
                            if (parts.Length < 2)
                                continue;

                            if (!int.TryParse(parts[0], out int major) || !int.TryParse(parts[1], out int minor))
                                continue;

                            // Check if version >= 3.7
                            if (major != 3 || minor < 7)
                                continue;

                            using (var installKey = pythonKey.OpenSubKey($@"{versionStr}\InstallPath"))
                            {
                                if (installKey != null)
                                {
                                    string installPath = installKey.GetValue("") as string;
                                    if (!string.IsNullOrEmpty(installPath) && Directory.Exists(installPath))
                                    {
                                        _log.Trace(LOG_SOURCE, $"Checking registry {hiveName} Python {versionStr}: {installPath}");
                                        
                                        var pythonDll = FindPythonDllInDirectory(installPath);
                                        if (pythonDll != null)
                                        {
                                            _log.Info(LOG_SOURCE, $"✓ Found Python {versionStr} from {hiveName} registry: {pythonDll}");
                                            return pythonDll;
                                        }
                                    }
                                }
                            }
                        }
                        catch (Exception ex)
                        {
                            _log.Trace(LOG_SOURCE, $"Error checking registry version {versionStr}: {ex.Message}");
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                _log.Trace(LOG_SOURCE, $"Error searching {hiveName} registry: {ex.Message}");
            }

            return null;
        }

        /// <summary>
        /// Find Python from PATH environment variable (Python 3.7+)
        /// </summary>
        private static string FindPythonFromPath()
        {
            _log.Debug(LOG_SOURCE, "Checking PATH environment variable...");
            
            try
            {
                string pathEnv = Environment.GetEnvironmentVariable("PATH");
                if (string.IsNullOrEmpty(pathEnv))
                    return null;

                var paths = pathEnv.Split(';');
                foreach (var path in paths)
                {
                    if (string.IsNullOrWhiteSpace(path))
                        continue;

                    try
                    {
                        string pythonExe = Path.Combine(path.Trim(), "python.exe");
                        _log.Trace(LOG_SOURCE, $"Checking PATH entry: {pythonExe}");
                        
                        if (File.Exists(pythonExe))
                        {
                            string dir = Path.GetDirectoryName(pythonExe);
                            var pythonDll = FindPythonDllInDirectory(dir);
                            
                            if (pythonDll != null)
                            {
                                return pythonDll;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        _log.Trace(LOG_SOURCE, $"Error checking PATH entry: {ex.Message}");
                    }
                }
            }
            catch (Exception ex)
            {
                _log.Debug(LOG_SOURCE, $"PATH search error: {ex.Message}");
            }

            _log.Debug(LOG_SOURCE, "No compatible Python found in PATH");
            return null;
        }

        /// <summary>
        /// Find Python DLL in a directory and verify it meets requirements
        /// </summary>
        private static string FindPythonDllInDirectory(string directory)
        {
            try
            {
                // Look for python3*.dll files (python3.dll, python37.dll, python38.dll, ..., python312.dll, etc.)
                var dllFiles = Directory.GetFiles(directory, "python3*.dll");
                
                foreach (var dllPath in dllFiles)
                {
                    string fileName = Path.GetFileName(dllPath);
                    
                    // Skip python3.dll (it's just a stub)
                    if (fileName == "python3.dll")
                        continue;
                    
                    _log.Trace(LOG_SOURCE, $"Checking: {dllPath}");
                    
                    // Get Python version from DLL
                    var version = GetPythonVersionFromDll(dllPath);
                    if (version == null)
                        continue;
                    
                    // Check if version is >= 3.7 and < 4.0
                    if (version.Major == 3 && version.Minor >= 7)
                    {
                        _log.Debug(LOG_SOURCE, $"Found Python {version.Major}.{version.Minor} DLL: {dllPath}");
                        
                        // Check for required packages
                        if (HasRequiredPackages(directory))
                        {
                            _log.Info(LOG_SOURCE, $"✓ Found Python {version.Major}.{version.Minor} with required packages: {dllPath}");
                            return dllPath;
                        }
                        else
                        {
                            _log.Debug(LOG_SOURCE, $"Python {version.Major}.{version.Minor} at {dllPath} missing required packages");
                        }
                    }
                    else
                    {
                        _log.Debug(LOG_SOURCE, $"Python version {version.Major}.{version.Minor} not supported (require 3.7+)");
                    }
                }
            }
            catch (Exception ex)
            {
                _log.Trace(LOG_SOURCE, $"Error checking directory {directory}: {ex.Message}");
            }
            
            return null;
        }

        /// <summary>
        /// Extract Python version from DLL filename (e.g., python39.dll -> 3.9, python312.dll -> 3.12)
        /// </summary>
        private static Version GetPythonVersionFromDll(string dllPath)
        {
            try
            {
                string fileName = Path.GetFileNameWithoutExtension(dllPath); // "python39" or "python312"
                
                // Extract version number from filename
                var match = System.Text.RegularExpressions.Regex.Match(fileName, @"python(\d)(\d+)");
                if (match.Success)
                {
                    int major = int.Parse(match.Groups[1].Value);
                    int minor = int.Parse(match.Groups[2].Value);
                    return new Version(major, minor);
                }
            }
            catch { }
            
            return null;
        }

        /// <summary>
        /// Check if a Python environment has required packages (PyTorch, Honeybee)
        /// </summary>
        private static bool HasRequiredPackages(string envDir)
        {
            try
            {
                string sitePackages = Path.Combine(envDir, "Lib", "site-packages");
                _log.Trace(LOG_SOURCE, $"Checking packages in: {sitePackages}");
                
                if (!Directory.Exists(sitePackages))
                {
                    _log.Trace(LOG_SOURCE, $"site-packages directory not found");
                    return false;
                }

                // Check for PyTorch
                bool hasTorch = Directory.Exists(Path.Combine(sitePackages, "torch"));
                _log.Trace(LOG_SOURCE, $"PyTorch: {(hasTorch ? "✓" : "✗")}");
                
                // Check for Honeybee/Ladybug
                bool hasHoneybee = Directory.Exists(Path.Combine(sitePackages, "honeybee"));
                bool hasLadybug = Directory.Exists(Path.Combine(sitePackages, "ladybug"));
                _log.Trace(LOG_SOURCE, $"Honeybee: {(hasHoneybee ? "✓" : "✗")}, Ladybug: {(hasLadybug ? "✓" : "✗")}");

                bool result = hasTorch && (hasHoneybee || hasLadybug);
                _log.Trace(LOG_SOURCE, $"Package check result: {(result ? "PASS" : "FAIL")}");
                
                return result;
            }
            catch (Exception ex)
            {
                _log.Trace(LOG_SOURCE, $"Error checking packages: {ex.Message}");
                return false;
            }
        }

        private static string ExtractModels()
        {
            string modelDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "Predicta", "Models");

            string versionFile = Path.Combine(modelDir, "version.txt");
            string currentVersion = Assembly.GetExecutingAssembly().GetName().Version.ToString();

            // Check if models already extracted and version matches
            if (Directory.Exists(modelDir) && File.Exists(versionFile))
            {
                try
                {
                    string extractedVersion = File.ReadAllText(versionFile).Trim();
                    if (extractedVersion == currentVersion)
                    {
                        Console.WriteLine("Models already extracted (version match)");
                        return modelDir;
                    }
                }
                catch { }
            }

            // Create directory
            Directory.CreateDirectory(modelDir);

            Console.WriteLine("Extracting embedded models...");

            // Extract all embedded .pth files
            var assembly = Assembly.GetExecutingAssembly();
            int extractedCount = 0;

            foreach (var resourceName in assembly.GetManifestResourceNames())
            {
                if (resourceName.Contains(".models.") && resourceName.EndsWith(".pth"))
                {
                    string fileName = GetResourceFileName(resourceName);
                    string targetPath = Path.Combine(modelDir, fileName);

                    using (Stream stream = assembly.GetManifestResourceStream(resourceName))
                    using (FileStream fileStream = File.Create(targetPath))
                    {
                        stream.CopyTo(fileStream);
                    }

                    extractedCount++;
                }
            }

            Console.WriteLine($"Extracted {extractedCount} model files");

            // Write version file
            File.WriteAllText(versionFile, currentVersion);

            return modelDir;
        }

        private static string ExtractPythonBackend()
        {
            string backendDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "Predicta", "PythonBackend");

            string versionFile = Path.Combine(backendDir, "version.txt");
            string currentVersion = Assembly.GetExecutingAssembly().GetName().Version.ToString();

            // Check if backend already extracted and version matches
            if (Directory.Exists(backendDir) && File.Exists(versionFile))
            {
                try
                {
                    string extractedVersion = File.ReadAllText(versionFile).Trim();
                    if (extractedVersion == currentVersion)
                    {
                        Console.WriteLine("Python backend already extracted (version match)");
                        return backendDir;
                    }
                }
                catch { }
            }

            // Create directory
            Directory.CreateDirectory(backendDir);

            Console.WriteLine("Extracting Python backend...");

            // Extract all embedded .py files
            var assembly = Assembly.GetExecutingAssembly();
            int extractedCount = 0;

            foreach (var resourceName in assembly.GetManifestResourceNames())
            {
                if (resourceName.Contains(".python_backend.") && resourceName.EndsWith(".py"))
                {
                    string fileName = GetResourceFileName(resourceName);
                    string targetPath = Path.Combine(backendDir, fileName);

                    using (Stream stream = assembly.GetManifestResourceStream(resourceName))
                    using (StreamReader reader = new StreamReader(stream))
                    {
                        File.WriteAllText(targetPath, reader.ReadToEnd());
                    }

                    extractedCount++;
                }
            }

            Console.WriteLine($"Extracted {extractedCount} Python files");

            // Write version file
            File.WriteAllText(versionFile, currentVersion);

            return backendDir;
        }

        private static string GetResourceFileName(string resourceName)
        {
            // Extract filename from resource name
            // Handle filenames with multiple dots (e.g., performance metrics)
            // e.g., "Predicta.models.ANN_1_e_005_0_4.0771max_0.0680mae...0.9980r2_4x176_109_187_106_EUI_sscsrsv.pth"
            //    -> "ANN_1_e_005_0_4.0771max_0.0680mae...0.9980r2_4x176_109_187_106_EUI_sscsrsv.pth"
            
            // Find the last occurrence of ".models." or ".python_backend."
            int modelsIndex = resourceName.LastIndexOf(".models.");
            if (modelsIndex >= 0)
            {
                return resourceName.Substring(modelsIndex + ".models.".Length);
            }
            
            int backendIndex = resourceName.LastIndexOf(".python_backend.");
            if (backendIndex >= 0)
            {
                return resourceName.Substring(backendIndex + ".python_backend.".Length);
            }
            
            // Fallback: use just the last part after the last dot
            int lastDot = resourceName.LastIndexOf('.');
            if (lastDot >= 0 && lastDot < resourceName.Length - 1)
            {
                return resourceName.Substring(lastDot + 1);
            }
            
            return resourceName;
        }

        // ====================================================================
        // Environment verification & self-repair
        // ====================================================================

        // Real tensor->numpy round trip: import succeeds even when the numpy
        // bridge is broken (e.g. numpy 2.x with torch built against 1.x), so
        // only an actual conversion catches the incompatibility.
        private const string SmokeTestCode =
            "import numpy, torch; torch.zeros(1).numpy(); " +
            "print('numpy=' + numpy.__version__ + ' torch=' + torch.__version__)";

        private const string NumpyRepairPackage = "numpy>=1.24,<2";

        /// <summary>
        /// Verify the selected Python environment can run predictions, and if a
        /// known-fixable problem is found (numpy/torch mismatch), repair it by
        /// installing a compatible numpy - all in a subprocess, BEFORE the
        /// embedded engine loads any native extensions.
        /// A fingerprint of the installed numpy/torch versions is cached after a
        /// successful check so healthy startups skip the (slow) subprocess.
        /// </summary>
        private static void VerifyAndRepairEnvironment()
        {
            string pythonExe = FindPythonExe();
            if (pythonExe == null)
            {
                _log.Warning(LOG_SOURCE,
                    "python.exe not found next to Python DLL - skipping subprocess " +
                    "environment check (in-engine check will still run)");
                return;
            }

            string fingerprint = GetEnvFingerprint();
            string markerPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "Predicta", "env_verified.txt");

            // Skip the slow subprocess check if this exact environment already passed
            try
            {
                if (File.Exists(markerPath) && File.ReadAllText(markerPath).Trim() == fingerprint)
                {
                    _log.Debug(LOG_SOURCE, "Environment fingerprint unchanged since last successful check - skipping smoke test");
                    return;
                }
            }
            catch { }

            _log.Info(LOG_SOURCE, "Running Python environment smoke test (numpy<->torch bridge)...");
            if (RunPythonSubprocess(pythonExe, $"-c \"{SmokeTestCode}\"", 120000, out string output))
            {
                _log.Info(LOG_SOURCE, $"✓ Environment smoke test passed: {LastLine(output)}");
                WriteEnvMarker(markerPath, fingerprint);
                return;
            }

            _log.Error(LOG_SOURCE, $"Environment smoke test FAILED:\n{output}");

            if (!LooksLikeNumpyIncompatibility(output))
            {
                // Unknown failure - do not pip-install blindly
                throw new Exception(
                    "Python environment check failed and the problem is not a known " +
                    "auto-fixable issue. See the Predicta log for details.\n" +
                    $"Python: {pythonExe}\nError:\n{Truncate(output, 800)}");
            }

            if (!ReadConfigFlag("AUTO_REPAIR", true))
            {
                throw new Exception(
                    "Incompatible NumPy/PyTorch combination detected and AUTO_REPAIR is " +
                    "disabled in config.txt.\n" +
                    $"Fix manually: \"{pythonExe}\" -m pip install \"{NumpyRepairPackage}\"\n" +
                    "Then restart Rhino.");
            }

            // --- Self-repair ---
            _log.Warning(LOG_SOURCE,
                $"Detected NumPy/PyTorch incompatibility. Attempting self-repair: " +
                $"pip install \"{NumpyRepairPackage}\" (disable via AUTO_REPAIR=false in config.txt)");

            bool pipOk = RunPythonSubprocess(pythonExe,
                $"-m pip install --disable-pip-version-check --no-input \"{NumpyRepairPackage}\"",
                600000, out string pipOutput);
            _log.Debug(LOG_SOURCE, $"pip output:\n{Truncate(pipOutput, 2000)}");

            if (!pipOk)
            {
                throw new Exception(
                    "Automatic repair failed (pip install did not succeed).\n" +
                    $"Fix manually: \"{pythonExe}\" -m pip install \"{NumpyRepairPackage}\"\n" +
                    $"pip said:\n{Truncate(pipOutput, 800)}");
            }

            // Re-verify after repair
            if (RunPythonSubprocess(pythonExe, $"-c \"{SmokeTestCode}\"", 120000, out string retryOutput))
            {
                _log.Info(LOG_SOURCE, $"✓ Environment repaired successfully: {LastLine(retryOutput)}");
                WriteEnvMarker(markerPath, GetEnvFingerprint());
                return;
            }

            throw new Exception(
                "Automatic repair ran but the environment is still broken.\n" +
                $"Fix manually: \"{pythonExe}\" -m pip install \"{NumpyRepairPackage}\"\n" +
                $"Error:\n{Truncate(retryOutput, 800)}");
        }

        /// <summary>
        /// Translate cryptic Python runtime errors into actionable messages.
        /// Used by components when surfacing errors on the Grasshopper canvas.
        /// </summary>
        public static string DescribePythonError(string message)
        {
            if (string.IsNullOrEmpty(message))
                return message;

            if (LooksLikeNumpyIncompatibility(message))
            {
                string pythonExe = FindPythonExe() ?? "python";
                return message + "\n" +
                    "Cause: the installed NumPy is incompatible with the installed PyTorch build " +
                    "(e.g. NumPy 2.x with torch compiled against NumPy 1.x), or NumPy is missing.\n" +
                    $"Fix: run  \"{pythonExe}\" -m pip install \"{NumpyRepairPackage}\"  and restart Rhino.\n" +
                    "(Predicta normally repairs this automatically at startup; see AUTO_REPAIR in config.txt.)";
            }

            return message;
        }

        private static bool LooksLikeNumpyIncompatibility(string text)
        {
            if (string.IsNullOrEmpty(text)) return false;
            return text.IndexOf("Numpy is not available", StringComparison.OrdinalIgnoreCase) >= 0
                || text.IndexOf("_ARRAY_API", StringComparison.Ordinal) >= 0
                || text.IndexOf("compiled using NumPy", StringComparison.OrdinalIgnoreCase) >= 0
                || text.IndexOf("Failed to initialize NumPy", StringComparison.OrdinalIgnoreCase) >= 0
                || text.IndexOf("No module named 'numpy'", StringComparison.OrdinalIgnoreCase) >= 0;
        }

        private static string FindPythonExe()
        {
            if (_pythonDllPath == null) return null;
            try
            {
                string exe = Path.Combine(Path.GetDirectoryName(_pythonDllPath), "python.exe");
                return File.Exists(exe) ? exe : null;
            }
            catch { return null; }
        }

        /// <summary>
        /// Cheap identity of the environment: DLL path + installed numpy/torch
        /// dist-info directory names (which include exact versions).
        /// Changes whenever anyone pip-installs a different numpy/torch.
        /// </summary>
        private static string GetEnvFingerprint()
        {
            try
            {
                string site = Path.Combine(Path.GetDirectoryName(_pythonDllPath), "Lib", "site-packages");
                string np = Directory.Exists(site)
                    ? Directory.GetDirectories(site, "numpy-*.dist-info").Select(Path.GetFileName).FirstOrDefault() ?? "none"
                    : "no-site-packages";
                string th = Directory.Exists(site)
                    ? Directory.GetDirectories(site, "torch-*.dist-info").Select(Path.GetFileName).FirstOrDefault() ?? "none"
                    : "no-site-packages";
                return _pythonDllPath + "|" + np + "|" + th;
            }
            catch
            {
                return _pythonDllPath + "|unknown";
            }
        }

        private static void WriteEnvMarker(string markerPath, string fingerprint)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(markerPath));
                File.WriteAllText(markerPath, fingerprint);
            }
            catch (Exception ex)
            {
                _log.Debug(LOG_SOURCE, $"Could not write env marker: {ex.Message}");
            }
        }

        private static bool RunPythonSubprocess(string pythonExe, string arguments, int timeoutMs, out string output)
        {
            try
            {
                var psi = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = pythonExe,
                    Arguments = arguments,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                };
                using (var proc = System.Diagnostics.Process.Start(psi))
                {
                    // Read stderr async to avoid deadlock when both pipes fill
                    var stderrTask = proc.StandardError.ReadToEndAsync();
                    string stdout = proc.StandardOutput.ReadToEnd();
                    if (!proc.WaitForExit(timeoutMs))
                    {
                        try { proc.Kill(); } catch { }
                        output = $"Python subprocess timed out after {timeoutMs / 1000}s";
                        return false;
                    }
                    string stderr = stderrTask.Result;
                    output = (stdout + "\n" + stderr).Trim();
                    return proc.ExitCode == 0;
                }
            }
            catch (Exception ex)
            {
                output = $"Failed to run python subprocess: {ex.Message}";
                return false;
            }
        }

        /// <summary>Read a boolean flag from %APPDATA%\Predicta\config.txt (KEY=true/false).</summary>
        private static bool ReadConfigFlag(string key, bool defaultValue)
        {
            try
            {
                string configPath = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                    "Predicta", "config.txt");
                if (!File.Exists(configPath)) return defaultValue;
                foreach (var line in File.ReadAllLines(configPath))
                {
                    var trimmed = line.Trim();
                    if (trimmed.StartsWith(key + "=", StringComparison.OrdinalIgnoreCase))
                    {
                        string value = trimmed.Substring(key.Length + 1).Trim();
                        if (bool.TryParse(value, out bool parsed)) return parsed;
                        if (value == "1") return true;
                        if (value == "0") return false;
                    }
                }
            }
            catch { }
            return defaultValue;
        }

        private static string LastLine(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return string.Empty;
            var lines = text.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            return lines.Length > 0 ? lines[lines.Length - 1] : string.Empty;
        }

        private static string Truncate(string text, int maxLength)
        {
            if (string.IsNullOrEmpty(text) || text.Length <= maxLength) return text;
            return text.Substring(0, maxLength) + "…(truncated)";
        }

        public static dynamic GetBackend()
        {
            if (!_initialized)
                Initialize();
            return _predictaBackend;
        }

        public static string GetModelsDirectory()
        {
            if (!_initialized)
                Initialize();
            return _modelsDirectory;
        }

        public static bool IsInitialized()
        {
            return _initialized;
        }
    }
}

