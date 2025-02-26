from data.ogb import OGB
from data.pygsd import PyGSDDataset
from dataset.DASBM_GraphCls.dasbmdataset import DASBMDataset
from dataset.MalNetTiny.maldataset import MalNetTinyDataset


def load_directed_graph(logger, args, name, root, k, node_split, node_split_id, edge_split, edge_split_id):
    if name.lower() in ("coraml", "citeseerdir", "chameleonfilterdir", "squirrelfilterdir", "wikics", "tolokers", 
                        "amazon-rating", "amazon-computers", "texas", "cornell", "wisconsin", "slashdot", "epinions", 
                        "wikitalk", "roman-empire", "actor", "cora", "citeseer", "pubmed", "twitch", "flickr", "reddit"):
        dataset = PyGSDDataset(args, name, root, k, node_split, node_split_id, edge_split, edge_split_id)
    elif name.lower() in ("arxivdir"):
        dataset = OGB(args, name, root, k, node_split, edge_split, edge_split_id)
    elif name.lower() in ("arxivdir"):
        dataset = OGB(args, name, root, k, node_split, edge_split, edge_split_id)
    elif name.lower()  == "dasbm":
            num_nodes_per_block_mean = data_param["num_nodes_per_block_mean"]
            prob_in_mean = data_param["prob_in_mean"]
            prob_next_mean = data_param["prob_next_mean"]
            prob_out_mean = data_param["prob_out_mean"]            
            dataset = DASBMDataset(
            num_nodes_per_block_mean,
            prob_in_mean,
            prob_next_mean,
            prob_out_mean,
            root=root
            )
    elif name.lower() == "malnettiny":
            # dataset = MalNetTiny(root=dataset_path)
            dataset = MalNetTinyDataset(root)
    if args.heterophily and name.lower() not in ("wikitalk", "slashdot", "epinions"):
        logger.info("Edge homophily: {}, Node homophily: {}, Linkx homophily: {}".format(round(dataset.edge_homophily, 4),
                                                                                       round(dataset.node_homophily, 4),
                                                                                       round(dataset.linkx_homophily, 4)))

    return dataset
