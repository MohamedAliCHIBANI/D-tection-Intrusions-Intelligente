import pandas as pd


def main():
    src_attack = "DDoS-Friday-no-metadata.parquet"
    src_benign = "Benign-Monday-no-metadata.parquet"
    dst = "ddos_scenario.parquet"

    df_attack = pd.read_parquet(src_attack)
    df_benign = pd.read_parquet(src_benign)

    # Sous-échantillons pour un scénario mixte (par défaut ~50k attaques, ~5k bénins)
    df_attack = df_attack.sample(n=min(50000, len(df_attack)), random_state=42)
    df_benign = df_benign.sample(n=min(5000, len(df_benign)), random_state=42)

    df_attack["Label"] = 1
    df_benign["Label"] = 0

    df = pd.concat([df_attack, df_benign], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # mélange

    df.to_parquet(dst, index=False)
    print(f"Écrit {dst} avec {len(df)} lignes (Label mixte attaque/benign)")


if __name__ == "__main__":
    main()