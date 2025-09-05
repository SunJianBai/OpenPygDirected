from model.a2dug import A2DUG
from model.Dirgnn import DirGNN
# from model.dagformer import DAGNN
from model.dagnn import DAGNN
from model.dgcn import DGCN
from model.dhypr import D_HYPR
from model.digae import DirectedGAE
# from model.digrac import DIGRAC
from model.digrac import DIGRAC
from model.dirgat import DirGAT
from model.dirgcn import DirGCN
from model.dirsage import DirSage
from model.dvae import DVAE
from model.edGNN import ACTIVATIONS
# from model.edGNN import ACTIVATIONS
from model.gat import GAT
from model.gcn import GCN
from model.magnet import ChebNet
from model.mgc import MGC
from model.adpa import ADPA
from model.utils import Args, DirectedGCNConvEncoder, DirectedInnerProductDecoder
import argparse
from model.fabernet import FABERNET
from model.lightdic import S2DiConv
from model.edgnnlayer import edGNNLayer
from model.digcn import DIGCN
from model.pace_vae import PACE_VAE


def get_model(model_name, dictArgs = None, cmdParseArgs = None, *targs, **kwargs):
    if model_name == "dirgnn":
        model = DirGNN(dictArgs['model_input_dim'], 
                       dictArgs['model_output_dim'],  
                       dictArgs['hidden_dim'], 
                       dictArgs['num_layers'], 
                       dictArgs['dropout'], 
                       dictArgs['conv_type'], 
                       dictArgs['jk'], 
                       dictArgs['normalize'], 
                       dictArgs['alpha'], dictArgs['learn_alpha'])
    elif model_name == "gcn":
        model = GCN(dictArgs['model_input_dim'], dictArgs['hidden_dim'], dictArgs['model_output_dim'],   dictArgs['num_layers'], dictArgs['dropout'])
    elif model_name == "gat":
        model = GAT(dictArgs['model_input_dim'], dictArgs['hidden_dim'], dictArgs['model_output_dim'],   dictArgs['num_layers'], dictArgs['dropout'])
    elif model_name == "dirgcn":
        model = DirGCN(dictArgs['model_input_dim'], dictArgs['model_output_dim'],  dictArgs['hidden_dim'], dictArgs['num_layers'], dictArgs['dropout'], dictArgs['jk'], dictArgs['normalize'], dictArgs['alpha'], dictArgs['learn_alpha'])
    elif model_name == "dirgat":
        model = DirGAT(dictArgs['model_input_dim'], dictArgs['model_output_dim'],  dictArgs['hidden_dim'], dictArgs['num_layers'], dictArgs['dropout'], dictArgs['jk'], dictArgs['normalize'], dictArgs['alpha'], dictArgs['learn_alpha'])
    elif model_name == "dirsage":
        model = DirSage(dictArgs['model_input_dim'], dictArgs['model_output_dim'],  dictArgs['hidden_dim'], dictArgs['num_layers'], dictArgs['dropout'], dictArgs['jk'], dictArgs['normalize'], dictArgs['alpha'], dictArgs['learn_alpha'])
    elif model_name == "mgc": 
        model = MGC(nn_type=dictArgs.get('mgc_nn_type', 'real'), 
                n_feat=dictArgs['mgc_model_input_dim'], 
                n_hid=dictArgs['mgc_hidden_dim'], 
                n_class=dictArgs['model_output_dim'], 
                enable_bias=dictArgs.get('mgc_enable_bias', True), 
                droprate=dictArgs['mgc_dropout'])
    elif model_name == 'adpa':  # pxy
        model = ADPA(r=dictArgs['adpa_r'], feat_dim=dictArgs['adpa_feat_dim'], hidden_dim=dictArgs['adpa_hidden_dim'], output_dim=dictArgs['model_output_dim'], num_nodes=dictArgs['adpa_num_nodes'], dropout=dictArgs['adpa_dropout'], prop_steps=dictArgs['adpa_prop_steps'], num_layers=dictArgs['adpa_num_layers'], task_level=dictArgs['adpa_task_level'])
    elif model_name == 'digae':
        encoder = DirectedGCNConvEncoder(
            dictArgs['model_input_dim'], 
            dictArgs['hidden_dim'], 
            dictArgs['model_output_dim'], 
            alpha=dictArgs['alpha'],  
            beta=dictArgs['beta'],
            self_loops=dictArgs['self_loops'], 
            adaptive=dictArgs['adaptive']
        )
        decoder = DirectedInnerProductDecoder()
        model   = DirectedGAE(encoder, decoder)
    elif model_name == "a2dug":
        args = Args(**{
            'num_nodes': dictArgs['num_nodes'],
            'in_channels': dictArgs['model_input_dim'],
            'out_channels': dictArgs['model_output_dim'],
            'hidden': dictArgs['hidden_dim'],
            'num_edge_layers': dictArgs['num_edge_layers'],
            'num_node_layers': dictArgs['num_node_layers'],
            'num_agg_layers': dictArgs['num_agg_layers'],
            'final_layers': dictArgs['final_layers'],
            'dropout': dictArgs['dropout'],
            'wo_agg': dictArgs['wo_agg'],
            'wo_mlp': dictArgs['wo_mlp'],
            'wo_undirected': dictArgs['wo_undirected'],
            'wo_directed': dictArgs['wo_directed'],
            'wo_adj': dictArgs['wo_adj'],
            'wo_transpose': dictArgs['wo_transpose'],
        })
        
        model = A2DUG(args, nlayers=dictArgs['num_layers'])
    elif model_name == 'fabernet':
        model = FABERNET(
            num_features=dictArgs['model_input_dim'],
            hidden_dim=dictArgs['fabernet_hidden_dim'],
            num_classes=dictArgs['model_output_dim'],
            num_layers=dictArgs.get('fabernet_num_layers', 2),
            dropout=dictArgs['dropout'],
            conv_type=dictArgs.get('fabernet_conv_type', "fabernet"),
            jumping_knowledge=dictArgs.get('fabernet_jk', False),
            normalize=dictArgs.get('normalize', False),
            alpha=dictArgs.get('alpha', 1 / 2),
            learn_alpha=dictArgs.get('learn_alpha', False),
            K_plus=dictArgs.get('fabernet_k_plus', 3),
            exponent=dictArgs.get('fabernet_exponent', -0.25),
            weight_penalty=dictArgs.get('fabernet_weight_penalty', 'exp'),
            lrelu_slope=dictArgs.get('fabernet_lrelu_slope', -1.0),
            zero_order=dictArgs.get('zero_order', False),
        )
    elif model_name == 'lightdic':  # pxy
        model = S2DiConv(data_name=dictArgs['lightdic_data_name'], prop_steps=dictArgs['lightdic_prop_steps'], r=dictArgs['lightdic_r'], q=dictArgs['lightdic_q'], feat_dim=dictArgs['lightdic_feat_dim'], edge_dim=dictArgs['lightdic_edge_dim'], output_dim=dictArgs['model_output_dim'], task_level=dictArgs['lightdic_task_level'])
    elif model_name == 'magnet':
        model = ChebNet(
            num_filter=dictArgs.get('magent_num_filter', 2),  # 默认值为 2
            dropout=dictArgs.get('magent_dropout', False)  # 默认不开启 dropout
            )
    elif model_name == 'digcn':
        args = Args(**{
            #'dataset': dictArgs['dataset'],
            'gpu_no': dictArgs.get('gpu-no', 0),
            'random_splits': dictArgs.get('random_splits', False),
            'runs': dictArgs.get('runs', 20),
            'epochs': dictArgs.get('epochs', 1000),
            'lr': dictArgs.get('lr', 0.01),
            'weight_decay': dictArgs.get('weight_decay', 0.0005),
            'early_stopping': dictArgs.get('early_stopping', 200),
            'hidden': dictArgs.get('hidden', 64),
            'dropout': dictArgs.get('dropout', 0.5),
            'alpha': dictArgs.get('alpha', 0.1),
            'recache': dictArgs.get('recache', True),
            'normalize_features': dictArgs.get('normalize-features', True),
            'adj_type': dictArgs.get('adj-type', 'or')
        })

        model = DIGCN(args,
            num_features=dictArgs['model_input_dim'],
            num_classes=dictArgs['model_output_dim']
            )
    elif model_name =='dagformer_na':
        model = DAGNN(emb_dim=dictArgs['emb_dim'], hidden_dim=dictArgs['hs'], out_dim=dictArgs['hs'],
                 max_n=dictArgs['max_n'], nvt=dictArgs['nvt'], hs=dictArgs['hs'], nz=dictArgs['nz'],num_nodes=dictArgs['emb_dim'])
        
            # model = eval(args.model)(args.nvt + 2, args.hs, args.hs,
            #       graph_args.max_n,
            #       graph_args.num_vertex_type,
            #       graph_args.START_TYPE,
            #       graph_args.END_TYPE,
            #       hs=args.hs,
            #       nz=args.nz,
            #       num_nodes=args.nvt+2,
            #       agg=args.dagnn_agg,
            #       num_layers=args.dagnn_layers, bidirectional=args.bidirectional,
            #       out_wx=args.dagnn_out_wx > 0, out_pool_all=args.dagnn_out_pool_all, out_pool=args.dagnn_out_pool,
            #       dropout=args.dagnn_dropout, abs_pe=args.pe, dag_attention=args.dag_attention, SAT=args.SAT, gps=args.gps)
    elif model_name =='dagnn':
        model = DAGNN(num_vocab=dictArgs['n'], max_seq_len=dictArgs['m'], emb_dim=cmdParseArgs.emb_dim,
                    hidden_dim=cmdParseArgs.emb_dim, encoder=targs[0],
                    w_edge_attr=cmdParseArgs.dagnn_wea, num_layers=cmdParseArgs.dagnn_layers, bidirectional=cmdParseArgs.dagnn_bidir,
                    agg=cmdParseArgs.dagnn_agg, mapper_bias=cmdParseArgs.dagnn_mapper_bias > 0,
                    out_wx=cmdParseArgs.dagnn_out_wx > 0, out_pool_all=cmdParseArgs.dagnn_out_pool_all, out_pool=cmdParseArgs.dagnn_out_pool,
                    dropout=cmdParseArgs.dagnn_dropout, num_class=dictArgs['numclass'])
    elif model_name =='digrac':  #用于图聚类任务
        model = DIGRAC(
            nfeat=dictArgs['nfeat'],              # 节点特征维度
            dropout=dictArgs['dropout'],          # Dropout比例
            hop=dictArgs['hop'],                  # DIMPA中的hop数（即传播层数）
            fill_value=dictArgs['tau'],           # 邻接归一化用的tau（0.5合适）
            hidden=dictArgs['hidden_dim'],        # 隐藏层维度（建议100-256之间）
            nclass=dictArgs['num_clusters'],       # 聚类簇数
        )
    elif model_name == "dgcn":
        model = DGCN(
            input_dim=dictArgs['model_input_dim'],
            hidden_dim=dictArgs['hidden_dim'],
            output_dim=dictArgs['model_output_dim'],
            dropout=dictArgs['dropout'],
            r=dictArgs['r']
            ) 
    elif model_name == 'dhypr':
        model = D_HYPR(
            input_dim=dictArgs['model_input_dim'],
            hidden_dim=dictArgs.get('hidden_dim', 32),
            output_dim=dictArgs['model_output_dim'],
            proximity=dictArgs.get('proximity', 1),
            dropout=dictArgs.get('dropout', 0.5)
        )
    elif model_name == 'edgnn':
        model = edGNNLayer(
            g=kwargs.get('graph'),  # 传入图对象
            node_dim=dictArgs['node_dim'],  # 节点特征维度
            edge_dim=dictArgs.get('edge_dim', None),  # 边特征维度
            out_feats=dictArgs['model_output_dim'],  # 输出类别数
            activation=ACTIVATIONS.get(dictArgs.get('activation', 'relu')),  # 激活函数
            dropout=dictArgs.get('dropout', 0.0),  # dropout 概率
            bias=dictArgs.get('bias', True),  # 是否使用偏置
            use_bn=dictArgs.get('use_bn', False)  # 是否使用批归一化
         )
    elif model_name == 'pace_vae':
        model = PACE_VAE(
            max_n = dictArgs['pace_vae_max_n'],
            nvt = dictArgs['pace_vae_nvt'],
            START_TYPE = dictArgs['pace_vae_ST'],
            END_TYPE = dictArgs['pace_vae_ET'],
            START_SYMBOL = dictArgs['pace_vae_SS'],
        )
    elif model_name == "dvae":
        model = DVAE(
            max_n=dictArgs['max_n'],
            nvt=dictArgs.get('nvt'),
            START_TYPE=dictArgs.get('START_TYPE',0),
            END_TYPE=dictArgs.get('END_TYPE',1),
            hs=dictArgs.get('hs'),
            nz=dictArgs.get('nz'),
            bidirectional=dictArgs.get('bidirectional', False),
        )
    return model
