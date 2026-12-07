import torch

def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        pp += p.nelement()
        print('\t layer size: {} --> {}'.format(p.size(), p.numel() ))
        # pp += p.numel()
    return pp

### chargement non sûr (mais ok si modèle est safe)
# rnn = torch.load('char-rnn-classification.pt',weights_only=False)
# lstm = torch.load('char-lstm-classification.pt',weights_only=False)
# print('RNN has {} parameters'.format( get_n_params(rnn) ))
# print('LSTM has {} parameters'.format( get_n_params(lstm) ))

### chargemetn modèles plus sûr
import rnn, lstm
couches_autorisees = [
    rnn.RNN,
    torch.nn.Linear,
    torch.nn.LogSoftmax,
    lstm.LSTMNet,
    torch.nn.LSTM
]
with torch.serialization.safe_globals(couches_autorisees):
    rnn = torch.load('char-rnn-classification.pt')
    print('RNN has {} parameters'.format( get_n_params(rnn) ))
    lstm = torch.load('char-lstm-classification.pt')
    print('LSTM has {} parameters'.format( get_n_params(lstm) ))

### il eût été mieux de sauvegarder que les poids avec :
# torch.save(model.state_dict(), "char-rnn-classification.pt")
### puis:
# model = rnn.RNN(input_size, hidden_size, output_size) # Instanciation modèle
# model.load_state_dict(torch.load("char-rnn-classification.pt", weights_only=True)) # True = valeur par défaut
