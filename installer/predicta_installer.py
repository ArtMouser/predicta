#!/usr/bin/env python3
"""
Predicta ML Plugin Installer
Automatically installs all dependencies including CUDA support
"""

import os
import sys
import subprocess
import platform
import urllib.request
import shutil
from pathlib import Path


class PredicaInstaller:
    def __init__(self):
        self.system = platform.system()
        self.conda_path = None
        self.has_nvidia_gpu = False
        self.cuda_compatible = False
        self.install_type = "gpu"  # or "cpu"
        self.rhino_installed = False
        self.disk_space_ok = False
        
    def print_header(self):
        print("=" * 60)
        print("   PREDICTA ML PLUGIN INSTALLER")
        print("   Building Performance Optimization with ML")
        print("=" * 60)
        print()
    
    def check_nvidia_gpu(self):
        """Check if system has NVIDIA GPU"""
        print("🔍 Checking for NVIDIA GPU...")
        
        if self.system == "Windows":
            try:
                result = subprocess.run(
                    ["nvidia-smi"], 
                    capture_output=True, 
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    print("✅ NVIDIA GPU detected!")
                    # Extract GPU info
                    for line in result.stdout.split('\n'):
                        if 'NVIDIA' in line and '|' in line:
                            print(f"   {line.strip()}")
                            break
                    self.has_nvidia_gpu = True
                    return True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
        
        print("⚠️  No NVIDIA GPU detected")
        return False
    
    def check_cuda_compatibility(self):
        """Check if GPU supports required CUDA version"""
        if not self.has_nvidia_gpu:
            return True
        
        print("\n🔍 Checking CUDA compatibility...")
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0:
                compute_cap = float(result.stdout.strip())
                print(f"   GPU Compute Capability: {compute_cap}")
                
                if compute_cap >= 3.7:
                    print("✅ GPU supports CUDA (PyTorch 2.0 compatible)")
                    self.cuda_compatible = True
                    return True
                else:
                    print(f"⚠️  GPU too old (compute cap {compute_cap} < 3.7)")
                    print("   Will install CPU-only version instead")
                    self.has_nvidia_gpu = False
                    return True
        except:
            print("⚠️  Could not check CUDA compatibility")
            print("   Continuing anyway (PyTorch will use available hardware)")
            self.cuda_compatible = True
            return True
    
    def check_rhino(self):
        """Check if Rhino is installed"""
        print("\n🔍 Checking for Rhino...")
        
        if self.system == "Windows":
            rhino_paths = [
                r"C:\Program Files\Rhino 7\System\Rhino.exe",
                r"C:\Program Files\Rhino 8\System\Rhino.exe",
                r"C:\Program Files\Rhino 6\System\Rhino.exe",
            ]
            
            for path in rhino_paths:
                if os.path.exists(path):
                    print(f"✅ Rhino found: {path}")
                    self.rhino_installed = True
                    return True
        
        print("⚠️  Rhino not found")
        print("   Predicta requires Rhino 7 or newer")
        print("   Download from: https://www.rhino3d.com/download/")
        
        return False
    
    def check_grasshopper(self):
        """Check if Grasshopper folder exists"""
        print("\n🔍 Checking for Grasshopper...")
        
        gh_folder = os.path.expandvars(r"%APPDATA%\Grasshopper")
        
        if os.path.exists(gh_folder):
            print(f"✅ Grasshopper found: {gh_folder}")
            return True
        else:
            print("ℹ️  Grasshopper folder not found")
            print("   This is OK if you haven't run Grasshopper yet.")
            print("   The folder will be created when you first open Grasshopper.")
            return True
    
    def check_conda(self):
        """Check if conda is installed"""
        print("\n🔍 Checking for Conda/Miniconda...")
        
        conda_paths = [
            os.path.expandvars(r"%USERPROFILE%\miniconda3\Scripts\conda.exe"),
            os.path.expandvars(r"%USERPROFILE%\anaconda3\Scripts\conda.exe"),
            os.path.expandvars(r"%USERPROFILE%\Miniconda3\Scripts\conda.exe"),
            os.path.expandvars(r"%USERPROFILE%\Anaconda3\Scripts\conda.exe"),
            "conda",  # In PATH
        ]
        
        for path in conda_paths:
            try:
                result = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    timeout=5
                )
                if result.returncode == 0:
                    self.conda_path = path
                    version = result.stdout.decode().strip()
                    print(f"✅ Conda found: {path}")
                    print(f"   Version: {version}")
                    return True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        
        print("❌ Conda not found")
        return False
    
    def check_existing_env(self):
        """Check if predicta environment already exists"""
        if not self.conda_path:
            return False
        
        print("\n🔍 Checking for existing 'predicta' environment...")
        
        try:
            result = subprocess.run(
                [self.conda_path, "env", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if "predicta" in result.stdout:
                print("✅ Found existing 'predicta' environment")
                return True
            else:
                print("ℹ️  No existing 'predicta' environment found")
                return False
        except:
            return False
    
    def check_disk_space(self):
        """Check available disk space"""
        print("\n🔍 Checking disk space...")
        
        try:
            total, used, free = shutil.disk_usage("C:\\")
            free_gb = free / (1024**3)
            
            required_gb = 5  # 5 GB minimum for PyTorch + deps
            
            print(f"   Free space on C:: {free_gb:.1f} GB")
            print(f"   Required: {required_gb} GB")
            
            if free_gb >= required_gb:
                print("✅ Sufficient disk space")
                self.disk_space_ok = True
                return True
            else:
                print(f"❌ Insufficient disk space (need {required_gb} GB)")
                return False
        except:
            print("⚠️  Could not check disk space")
            return True
    
    def install_miniconda(self):
        """Download and install Miniconda"""
        print("\n📦 Installing Miniconda...")
        print("   This will take a few minutes...")
        
        if self.system == "Windows":
            url = "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe"
            installer_path = "miniconda_installer.exe"
        else:
            print("❌ Automatic installation only supported on Windows")
            print("   Please install Miniconda manually from:")
            print("   https://docs.conda.io/en/latest/miniconda.html")
            return False
        
        # Download
        print(f"   Downloading from {url}")
        try:
            urllib.request.urlretrieve(url, installer_path)
        except Exception as e:
            print(f"❌ Download failed: {e}")
            return False
        
        # Install silently
        print("   Installing... (this may take 5-10 minutes)")
        try:
            install_dir = os.path.expandvars(r"%USERPROFILE%\miniconda3")
            subprocess.run(
                [installer_path, "/S", f"/D={install_dir}"],
                check=True
            )
            print("✅ Miniconda installed successfully")
            self.conda_path = os.path.join(install_dir, "Scripts", "conda.exe")
            os.remove(installer_path)
            return True
        except Exception as e:
            print(f"❌ Installation failed: {e}")
            return False
    
    def choose_install_type(self):
        """Let user choose installation type"""
        print("\n" + "=" * 60)
        print("INSTALLATION TYPE")
        print("=" * 60)
        
        if self.has_nvidia_gpu:
            print("\n✨ NVIDIA GPU detected! GPU acceleration available.")
            print("\nRecommended: GPU-accelerated version")
            print("   - 10x faster for large optimization runs")
            print("   - Required for millions of predictions")
            print("   - Download size: ~2 GB")
            print()
            print("Options:")
            print("  1. GPU-accelerated (Recommended) [~2 GB]")
            print("  2. CPU-only (Not recommended for BPO) [~150 MB]")
            print()
            choice = input("Choose installation type (1 or 2) [1]: ").strip()
            
            if choice == "2":
                self.install_type = "cpu"
                print("\n⚠️  WARNING: CPU-only installation selected.")
                print("   Large optimization runs will be 10x slower!")
                confirm = input("   Continue with CPU-only? (yes/no) [no]: ").strip().lower()
                if confirm != "yes":
                    self.install_type = "gpu"
            else:
                self.install_type = "gpu"
        else:
            print("\n⚠️  No NVIDIA GPU detected.")
            print("\nOnly CPU installation available.")
            print("   - Works on any computer")
            print("   - Slower for large optimization runs (10x)")
            print("   - Download size: ~150 MB")
            print()
            self.install_type = "cpu"
            input("Press Enter to continue with CPU installation...")
    
    def create_environment(self):
        """Create conda environment"""
        env_file = f"predicta_environment_{self.install_type}.yml"
        
        print(f"\n📦 Installing Predicta {self.install_type.upper()} environment...")
        print("   This will take 10-20 minutes (downloading ~2 GB for GPU, ~150 MB for CPU)...")
        print("   Please be patient...\n")
        
        if not os.path.exists(env_file):
            print(f"❌ Environment file not found: {env_file}")
            return False
        
        try:
            # Remove existing environment if it exists
            subprocess.run(
                [self.conda_path, "env", "remove", "-n", "predicta", "-y"],
                capture_output=True
            )
            
            # Create new environment
            result = subprocess.run(
                [self.conda_path, "env", "create", "-f", env_file],
                text=True
            )
            
            if result.returncode == 0:
                print("\n✅ Python environment installed successfully!")
                return True
            else:
                print("\n❌ Environment installation failed!")
                return False
                
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Environment installation failed!")
            print(f"   Error: {e}")
            return False
    
    def install_plugin(self):
        """Copy plugin to Grasshopper Libraries folder"""
        print("\n📦 Installing Grasshopper plugin...")
        
        gh_libraries = os.path.expandvars(r"%APPDATA%\Grasshopper\Libraries")
        
        if not os.path.exists(gh_libraries):
            os.makedirs(gh_libraries)
            print(f"   Created directory: {gh_libraries}")
        
        # Copy Predicta.gha
        plugin_source = "Predicta.gha"
        if not os.path.exists(plugin_source):
            print("⚠️  Predicta.gha not found in current directory")
            print(f"   Please copy Predicta.gha manually to:")
            print(f"   {gh_libraries}")
            return False
        
        plugin_dest = os.path.join(gh_libraries, "Predicta.gha")
        try:
            shutil.copy2(plugin_source, plugin_dest)
            print(f"✅ Plugin installed to: {plugin_dest}")
            return True
        except Exception as e:
            print(f"❌ Failed to copy plugin: {e}")
            return False
    
    def create_config_file(self):
        """Create configuration file with Python path"""
        print("\n⚙️  Creating configuration...")
        
        python_dll = os.path.expandvars(
            r"%USERPROFILE%\miniconda3\envs\predicta\python39.dll"
        )
        
        config_dir = os.path.expandvars(r"%APPDATA%\Predicta")
        if not os.path.exists(config_dir):
            os.makedirs(config_dir)
        
        config_file = os.path.join(config_dir, "config.txt")
        try:
            with open(config_file, "w") as f:
                f.write(f"PYTHON_DLL={python_dll}\n")
                f.write(f"INSTALL_TYPE={self.install_type}\n")
            
            print(f"✅ Configuration saved to: {config_file}")
            return True
        except Exception as e:
            print(f"⚠️  Could not create config file: {e}")
            return False
    
    def test_installation(self):
        """Test if PyTorch can see GPU"""
        print("\n🧪 Testing installation...")
        
        python_exe = os.path.expandvars(
            r"%USERPROFILE%\miniconda3\envs\predicta\python.exe"
        )
        
        test_script = """
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")
"""
        
        try:
            result = subprocess.run(
                [python_exe, "-c", test_script],
                capture_output=True,
                text=True,
                timeout=30
            )
            print(result.stdout)
            
            if self.install_type == "gpu" and "CUDA available: True" in result.stdout:
                print("✅ GPU acceleration working!")
                return True
            elif self.install_type == "cpu" and "CUDA available: False" in result.stdout:
                print("✅ CPU installation working!")
                return True
            elif self.install_type == "gpu":
                print("⚠️  GPU installation but CUDA not available")
                print("   Predictions will still work but on CPU")
                return True
            else:
                return True
                
        except Exception as e:
            print(f"⚠️  Could not test installation: {e}")
            return True
    
    def print_summary(self):
        """Print installation summary"""
        print("\n" + "=" * 60)
        print("🎉 INSTALLATION COMPLETE!")
        print("=" * 60)
        print()
        print(f"Installation type: {self.install_type.upper()}")
        print()
        print("Next steps:")
        print("  1. Close and reopen Rhino/Grasshopper")
        print("  2. Look for 'Predicta' tab in Grasshopper")
        print("  3. Drag 'Predicta ML' component to canvas")
        print()
        
        if self.install_type == "gpu":
            print("⚡ GPU acceleration enabled!")
            print("   Perfect for large optimization runs")
        else:
            print("💻 CPU-only mode")
            print("   Consider upgrading to GPU for faster optimization")
        
        print()
        print("Documentation: https://github.com/yourname/predicta")
        print("Support: verkhovskiy@campus.technion.ac.il")
        print()
        print("=" * 60)
    
    def run(self):
        """Main installation flow"""
        self.print_header()
        
        # Phase 1: Check prerequisites
        print("=" * 60)
        print("PHASE 1: CHECKING PREREQUISITES")
        print("=" * 60)
        
        self.check_nvidia_gpu()
        if self.has_nvidia_gpu:
            self.check_cuda_compatibility()
        
        self.check_rhino()
        self.check_grasshopper()
        self.check_disk_space()
        
        has_conda = self.check_conda()
        has_existing_env = self.check_existing_env() if has_conda else False
        
        # Summary
        print("\n" + "=" * 60)
        print("PREREQUISITE CHECK SUMMARY")
        print("=" * 60)
        print(f"✓ Rhino: {'Installed' if self.rhino_installed else 'Not found'}")
        print(f"✓ NVIDIA GPU: {'Yes' if self.has_nvidia_gpu else 'No (CPU-only)'}")
        print(f"✓ Conda: {'Installed' if has_conda else 'Not installed'}")
        print(f"✓ Predicta env: {'Exists' if has_existing_env else 'Not found'}")
        print(f"✓ Disk space: {'OK' if self.disk_space_ok else 'Insufficient'}")
        print()
        
        if not self.rhino_installed:
            print("⚠️  Warning: Rhino not detected. The plugin requires Rhino 7+.")
            proceed = input("Continue anyway? (yes/no) [yes]: ").strip().lower()
            if proceed == "no":
                return False
        
        if not self.disk_space_ok:
            print("❌ Insufficient disk space. Please free up space and try again.")
            return False
        
        proceed = input("\nContinue with installation? (yes/no) [yes]: ").strip().lower()
        if proceed == "no":
            print("Installation cancelled")
            return False
        
        # Phase 2: Installation
        print("\n" + "=" * 60)
        print("PHASE 2: INSTALLING DEPENDENCIES")
        print("=" * 60)
        
        # Install Miniconda if needed
        if not has_conda:
            install_conda = input("\nInstall Miniconda automatically? (yes/no) [yes]: ").strip().lower()
            if install_conda != "no":
                if not self.install_miniconda():
                    return False
            else:
                print("❌ Conda is required. Please install Miniconda manually.")
                return False
        
        # Choose installation type
        self.choose_install_type()
        
        # Create environment if needed
        if has_existing_env:
            recreate = input("\nRecreate existing environment? (yes/no) [no]: ").strip().lower()
            if recreate == "yes":
                if not self.create_environment():
                    return False
            else:
                print("✅ Using existing environment")
        else:
            if not self.create_environment():
                return False
        
        # Phase 3: Install Plugin
        print("\n" + "=" * 60)
        print("PHASE 3: INSTALLING PREDICTA PLUGIN")
        print("=" * 60)
        
        self.install_plugin()
        self.create_config_file()
        self.test_installation()
        
        # Summary
        self.print_summary()
        
        return True


if __name__ == "__main__":
    installer = PredicaInstaller()
    try:
        success = installer.run()
        if not success:
            input("\nPress Enter to exit...")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n❌ Installation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        input("\nPress Enter to exit...")
        sys.exit(1)
    
    input("\nPress Enter to exit...")



