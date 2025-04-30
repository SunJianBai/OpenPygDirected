
from data.DAG import DAG
from data.DBLP import DBLP 
from data.DIG import DIG 
from data.DAG import DAG
from data.DAG_data import DAG_data
from data.Actor import Actor
from data.Air import Air
from data.AmComputer import AmComputer
from data.AmPhoto import AmPhoto
from data.AmRating import AmRating
from data.Blog import Blog
from data.Chameleonfilterdir import Chameleonfilterdir
from data.CiteseerDAG import CiteseerDAG
from data.Citeseerdir import Citeseerdir
from data.CoraDAG import CoraDAG
from data.Corafull import Corafull
from data.Coraml import Coraml
from data.Cornell import Cornell
from data.Epinions import Epinions
from data.Genius import Genius
from data.Lead_Lag import Lead_Lag
from data.Migration import Migration
from data.Pokec import Pokec
from data.RomanEmpire import RomanEmpire
from data.SelfCitation import SelfCitation
from data.Slashdot import Slashdot
from data.SnapPatents import SnapPatents
from data.Squirrelfilterdir import Squirrelfilterdir
from data.Survey import Survey
from data.Telegram import Telegram
from data.Texas import Texas
from data.Tolokers import Tolokers
from data.Washington import Washington
from data.Wiki import Wiki
from data.Wikics import Wikics
from data.Wikitalk import Wikitalk
from data.Wisconsin import Wisconsin
from data.dasbmdataset import DASBMDataset
from data.maldataset import MalNetTinyDataset
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.nodeproppred import PygNodePropPredDataset


def load_dig_dag_graph(logger,name, root ):#logger, 
    logger.info(f'processing dataset: {name} ')
    if name.lower() in ['actor']:
        dataset = Actor(root)
    elif name.lower() in ['air']:
        dataset = Air(root)
    elif name.lower() in ['am_computer']:
        dataset = AmComputer(root)
    elif name.lower() in ['amazon_rating']:
        dataset = AmRating(root)
    elif name.lower() in ['am_photo']:
        dataset = AmPhoto(root)
    elif name.lower() in ['blog']:
        dataset = Blog(root)
    elif name.lower() in ['bn','na_6','na_12']:
        dataset = DAG_data(name, root)
    elif name.lower() in ['chameleonfilterdir']:
        dataset = Chameleonfilterdir(root)
    elif name.lower() in ['citeseerdir']:
        dataset = Citeseerdir(root)
    elif name.lower() in ['citeseerdag']:
        dataset = CiteseerDAG(root)
    elif name.lower() in ['cora_full']:
        dataset = Corafull(root)
    elif name.lower() in ['coraml']:
        dataset = Coraml(root)
    elif name.lower() in ['coradag']:
        dataset = CoraDAG(root)
    elif name.lower() in ['cornell']:
        dataset = Cornell(root)
    elif name.lower() in ['dblp']:
        dataset = DBLP(root)
    elif name.lower() in ['epinions']:
        dataset = Epinions(root)        
    elif name.lower() in ['genius']:
        dataset = Genius(root)
    elif name.lower() in ['lead_lag']:
        dataset = Lead_Lag(root)
    elif name.lower() in ['migration']:
        dataset = Migration(root)
    elif name.lower() in ['pokec']:
        dataset = Pokec(root)
    elif name.lower() in ['roman-empire']:
        dataset = RomanEmpire(root)
    elif name.lower() in ['self-citation']:
        dataset = SelfCitation(root)
    elif name.lower() in ['slashdot']:
        dataset = Slashdot(root)
    elif name.lower() in ['snap_patents']:
        dataset = SnapPatents(root)
    elif name.lower() in ['squirrelfilterdir']:
        dataset = Squirrelfilterdir(root)
    elif name.lower() in ['survey']:
        dataset = Survey(root)
    elif name.lower() in ['telegram']:
        dataset = Telegram(root)   
    elif name.lower() in ['texas']:
        dataset = Texas(root)
    elif name.lower() in ['tolokers']:
        dataset = Tolokers(root)
    elif name.lower() in ['washington']:
        dataset = Washington(root)
    elif name.lower() in ['wiki']:
        dataset = Wiki(root)
    elif name.lower() in ['wikics']:
        dataset = Wikics(root)
    elif name.lower() in ['wikitalk']:
        dataset = Wikitalk(root)
    elif name.lower() in ['wisconsin']:
        dataset = Wisconsin(root)   
    elif name.lower() in ['malnettiny']:
            # dataset = MalNetTiny(root=dataset_path)
        dataset = MalNetTinyDataset(root)
    elif name.lower() in ['ogbg-code2']:
        dataset = PygGraphPropPredDataset(name = 'ogbg-code2', root = root)

    elif name.lower() in ['ogbn-products', 'ogbn-proteins', 'ogbn-arxiv', 'ogbn-papers100M', 'ogbn-mag']:
        dataset = PygNodePropPredDataset(name = name, root = root)  
        
    elif name.lower() == 'arxiv-year':
        dataset = PygNodePropPredDataset(name = 'ogbn_arxiv', root = root)
        # evaluator = Evaluator(name="ogbn-arxiv")
    #     # y = even_quantile_labels(dataset._data.node_year.flatten().numpy(), nclasses=5, verbose=False)
    #     # dataset._data.y = torch.as_tensor(y).reshape(-1, 1)
    #     # Tran, val and test masks are required during preprocessing. Setting them here to dummy values as
    #     # they are overwritten later for this dataset (see get_dataset_split function below)
    #     dataset._data.train_mask, dataset._data.val_mask, dataset._data.test_mask = 0, 0, 0
    else:
        raise ValueError(f"Unsupported dataset name: {name}")
    if name.lower() in ['na_6','na_12','bn','self-citation','ogbg-code2']:
        data = DAG(name,dataset)
    else:
        data = DIG(dataset.x, dataset.edge_index, dataset.edge_weight, dataset.y, dataset.adj, dataset.num_nodes, dataset.num_classes, init_data=dataset)
    
        

    # if args.heterophily and name.lower() not in ("wikitalk", "slashdot", "epinions"):
    #     logger.info("Edge homophily: {}, Node homophily: {}, Linkx homophily: {}".format(round(dataset.edge_homophily, 4),
    #                                                                                    round(dataset.node_homophily, 4),
    #                                                                                    round(dataset.linkx_homophily, 4)))

    return data
