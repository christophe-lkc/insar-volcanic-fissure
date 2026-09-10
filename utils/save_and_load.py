import pickle


def save_with_pickle(data, filename='insar_data.pkl'):
    """Saves variables with pickle"""
    with open(filename, 'wb') as f:
        pickle.dump({'data': data}, f)
    print(f"Data saved to {filename}")

def load_with_pickle(filename='insar_data.pkl'):
    """Loads variables from pickle"""
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    output = data['data']
    print(f"Data loaded from {filename}")
    return output
