using System;
using System.Drawing;
using System.IO;
using System.Reflection;
using Grasshopper.Kernel;

namespace Predicta
{
    public class PredicaInfo : GH_AssemblyInfo
    {
        public override string Name => "Predicta";

        public override Bitmap Icon
        {
            get
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    var resourceName = "Predicta.Icons.Predicta_Plugin_24x24.png";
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

        public override string Description => 
            "ML-based Building Performance Optimization with GPU acceleration. " +
            "Predicts EUI (Energy Use Intensity) and TA (Thermal Autonomy) using pre-trained PyTorch models.";

        public override Guid Id => new Guid("A1B2C3D4-E5F6-4A5B-8C9D-0E1F2A3B4C5D");

        public override string AuthorName => "Artem Verkhovskiy";

        public override string AuthorContact => "verkhovskiy@campus.technion.ac.il";
        
        public override string Version => "1.0.14";
    }
}

