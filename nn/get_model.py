
from .dirgnn import DirGNN

def get_model(model_name, dictArgs = None, cmdParseArgs = None, *targs, **kwargs):
    if model_name == "dirgnn":
        model = DirGNN(dictArgs['model_input_dim'], dictArgs['model_output_dim'],  dictArgs['hidden_dim'], dictArgs['num_layers'], dictArgs['dropout'], dictArgs['conv_type'], dictArgs['jk'], dictArgs['normalize'], dictArgs['alpha'], dictArgs['learn_alpha'])
    return model