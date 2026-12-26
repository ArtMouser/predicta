import numpy as np
import pandas as pd
from scipy.stats import qmc  # Import LatinHypercube from scipy

# User-defined variables
num_samples = 100000  # Number of samples to generate (original LHS samples)
sampling_type = "LHS"  # "LHS" or "Random"

exterior_sides_list = ["e", "n", "s", "w", "es", "ne", "ns", "nw", "we", "ws", "ens", "enw", "esw", "nsw", "enws"]
insulation_values = [0, 0.025, 0.05]
glazing_types = [0, 1]

for exterior_sides in exterior_sides_list:
    for insulation in insulation_values:
        for glazing_type in glazing_types:
            params = {
                'width': {'min': 2, 'max': 16},
                'length': {'min': 2, 'max': 16},
                'height': {'min': 2.5, 'max': 5},
                'rotation': {'min': -45, 'max': 45},
            }

            sides = ['north', 'south', 'east', 'west']

            fixed_params = {}
            sampled_params = {}

            for side in sides:
                if side[0] in exterior_sides:
                    sampled_params[f'{side}_wwr'] = {'min': 0, 'max': 1}
                    sampled_params[f'{side}_shade_size'] = {'min': 0, 'max': 4}
                    sampled_params[f'{side}_csr'] = {'min': 0, 'max': 1}
                    sampled_params[f'{side}_adiabatic'] = {'min': 0, 'max': 1}
                else:
                    fixed_params[f'{side}_wwr'] = 0
                    fixed_params[f'{side}_shade_size'] = 0
                    fixed_params[f'{side}_csr'] = 0
                    fixed_params[f'{side}_adiabatic'] = 1

            # Combine sampled parameters
            params.update(sampled_params)

            param_names = list(params.keys())
            n_var = len(param_names)

            # Generate samples based on sampling_type
            if sampling_type == "LHS":
                # Use LatinHypercube from scipy
                sampler = qmc.LatinHypercube(d=n_var)
                lhs_samples = sampler.random(n=num_samples)
                samples = pd.DataFrame(lhs_samples, columns=param_names)
            elif sampling_type == "Random":
                # Random Sampling
                random_samples = np.random.rand(num_samples, n_var)
                samples = pd.DataFrame(random_samples, columns=param_names)
            else:
                raise ValueError("Invalid sampling_type. Choose 'LHS' or 'Random'.")

            # Scale the samples
            for param in param_names:
                min_val = params[param]['min']
                max_val = params[param]['max']
                samples[param] = samples[param] * (max_val - min_val) + min_val

            # Add fixed parameters
            for param, value in fixed_params.items():
                samples[param] = value

            # Add insulation and glazing_type
            samples['insulation'] = insulation
            samples['glazing_type'] = glazing_type

            # Arrange columns in the specified order
            column_order = [
                'width', 'length', 'height', 'rotation',
                'north_wwr', 'west_wwr', 'south_wwr', 'east_wwr',
                'north_shade_size', 'west_shade_size', 'south_shade_size', 'east_shade_size',
                'north_csr', 'west_csr', 'south_csr', 'east_csr',
                'north_adiabatic', 'west_adiabatic', 'south_adiabatic', 'east_adiabatic',
                'insulation', 'glazing_type'
            ]

            # Ensure all required columns are present
            for col in column_order:
                if col not in samples.columns:
                    samples[col] = np.nan  # or any default value you prefer

            samples = samples[column_order]

            # Generate additional extreme samples (10% of num_samples)
            if sampling_type == "LHS":
                num_extreme_samples = int(num_samples * 0.1)
                extreme_samples_list = []

                for _ in range(num_extreme_samples):
                    # Start with a random sample
                    sample = {}
                    for param in param_names:
                        min_val = params[param]['min']
                        max_val = params[param]['max']
                        sample[param] = np.random.uniform(min_val, max_val)

                    # Add fixed parameters
                    for param, value in fixed_params.items():
                        sample[param] = value

                    # Decide which parameters to fix to extreme values
                    # Possible extreme parameters
                    extreme_params = []
                    for side in sides:
                        if side[0] in exterior_sides:
                            extreme_params.extend([
                                f'{side}_wwr',
                                f'{side}_shade_size',
                                f'{side}_csr',
                                f'{side}_adiabatic'
                            ])

                    # Randomly choose how many parameters to fix (at least one)
                    num_params_to_fix = np.random.randint(1, len(extreme_params) + 1)
                    params_to_fix = np.random.choice(extreme_params, size=num_params_to_fix, replace=False)

                    # Fix selected parameters to extreme values
                    for param in params_to_fix:
                        if 'wwr' in param or 'shade_size' in param or 'csr' in param:
                            sample[param] = 0  # Set to minimum extreme value
                        elif 'adiabatic' in param:
                            sample[param] = 1  # Set to maximum extreme value

                    # Add insulation and glazing_type
                    sample['insulation'] = insulation
                    sample['glazing_type'] = glazing_type

                    # Append sample to list
                    extreme_samples_list.append(sample)

                # Convert the list of extreme samples to a DataFrame
                extreme_samples = pd.DataFrame(extreme_samples_list)

                # Append extreme samples to the original samples
                samples = pd.concat([samples, extreme_samples], ignore_index=True)

            # Create filename based on specifications
            prefix = 'ds' if sampling_type == 'LHS' else 'ts'
            num_sides = len(exterior_sides)
            sides_str = ''.join(sorted(exterior_sides))
            filename = f"{prefix}_{num_sides}_{sides_str}_i-{insulation}_g-{glazing_type}.csv"

            # Save to CSV
            samples.to_csv(filename, index=False)

            print(f"Generated CSV: {filename}")