import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from agajjar_gdsc_predictor import AgajjarGDSCPredictor

predictor = AgajjarGDSCPredictor(model_dir=".")

sample_smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

print("\nRunning pipeline test for local inference...", flush=True)
mean_ic50, std_ic50 = predictor.predict_molecule(sample_smiles)

if mean_ic50 is not None:
    print("\n======================================")
    print("LOCAL INFERENCE ENGINE IS FULLY OPERATIONAL!")
    print(f"Predicted Mean LN_IC50: {mean_ic50:.4f}")
    print(f"Predicted Std Dev:      {std_ic50:.4f}")
    print("======================================\n")
