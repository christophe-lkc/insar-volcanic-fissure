import pickle


def save_with_pickle(data, filename='insar_data.pkl'):
    """Sauvegarde les variables avec pickle"""
    with open(filename, 'wb') as f:
        pickle.dump({'data': data}, f)
    print(f"✓ Données sauvegardées dans {filename}")

def load_with_pickle(filename='insar_data.pkl'):
    """Charge les variables depuis pickle"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    output = data['data']
    print(f"✓ Données chargées depuis {filename}")
    return output
