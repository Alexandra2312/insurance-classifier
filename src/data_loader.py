def load_company_list(path=r'C:\Users\alexa\OneDrive\Desktop\insurance_classifier\data\ml_insurance_challenge.xlsx'):
    """Loads the company list Excel file as a DataFrame."""
    df = pd.read_excel(path)
    print("✅ Loaded company list with shape:", df.shape)
    return df

def load_taxonomy(path=r'C:\Users\alexa\OneDrive\Desktop\insurance_classifier\data\insurance_taxonomy.xlsx'):
    """Loads the insurance taxonomy Excel file as a DataFrame."""
    df = pd.read_excel(path)
    print("✅ Loaded insurance taxonomy with shape:", df.shape)
    return df
