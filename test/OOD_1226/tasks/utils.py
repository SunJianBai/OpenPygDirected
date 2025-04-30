import numpy as np
import torch

from sklearn.metrics import roc_auc_score, f1_score


def accuracy(output, labels, return_idx=False):
    pred = output.max(1)[1].type_as(labels)
    correct = pred.eq(labels).double()
    if not return_idx:
        return (correct.sum() / len(labels) * 100.0).item()
    else:
        return (correct.sum() / len(labels) * 100.0).item(), np.where(correct.cpu()==1)


def auc(output, labels):
    output = output.detach().cpu().numpy()
    # output[np.where(np.isnan(output) == True)] = 0
    minus = np.max(output, axis=1).reshape((output.shape[0],1))
    exp = np.exp(output - minus)
    y_score = exp / np.sum(exp, axis=1).reshape((exp.shape[0], 1))
    try:
        score = roc_auc_score(labels.cpu(), y_score, multi_class='ovr')
    except:
        score = roc_auc_score(labels.cpu(), y_score[:, 1])
    return score * 100.0


def macro_f1(output, labels):
    pred = output.max(1)[1].type_as(labels)
    return f1_score(labels.cpu(), pred.cpu(), average='macro') * 100.0


def adjust_learning_rate(optimizer, lr, epoch):
    if epoch <= 50:
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr * epoch / 50


def add_labels(features, labels, idx, num_classes):
    onehot = np.zeros([features.shape[0], num_classes])
    onehot[idx, labels[idx]] = 1
    return np.concatenate([features, onehot], axis=-1)


def link_cls_train(model, train_query_edges, train_labels, device, optimizer, loss_fn, loss_weight):
    model.train()
    model.base_model.query_edges = train_query_edges
    optimizer.zero_grad()
    if loss_weight is not None:
        train_output, contrastive_loss = model.model_forward(None, device, train_flag=1)
        loss_train = loss_fn(train_output, train_labels) + loss_weight * contrastive_loss
    else:
        train_output = model.model_forward(None, device)
        loss_train = loss_fn(train_output, train_labels)
    acc_train = accuracy(train_output, train_labels)
    loss_train.backward()
    optimizer.step()
    return loss_train.item(), acc_train


def link_cls_mini_batch_train(model, train_query_edges, train_loader, train_labels, device, optimizer, loss_fn, loss_weight):
    model.train()
    correct_num = 0
    loss_train_sum = 0.
    for batch in train_loader:
        train_idx = torch.unique(train_query_edges[batch].reshape(-1))
        node_idx_map_dict = {train_idx[i].item(): i
                             for i in range(len(torch.unique(train_query_edges[batch].reshape(-1))))}
        row, col = train_query_edges[batch].T
        row = torch.tensor([node_idx_map_dict[row[i].item()] for i in range(len(row))])
        col = torch.tensor([node_idx_map_dict[col[i].item()] for i in range(len(col))])
        model.base_model.query_edges = torch.stack((row, col)).T
        if loss_weight is not None:
            train_output, contrastive_loss = model.model_forward(None, device, train_flag=1)
            loss_train = loss_fn(train_output, train_labels) + loss_weight * contrastive_loss
        else:
            train_output = model.model_forward(train_idx, device, train_query_edges[batch])
            loss_train = loss_fn(train_output, train_labels[batch])
        pred = train_output.max(1)[1].type_as(train_labels)
        correct_num += pred.eq(train_labels[batch]).double().sum()
        loss_train_sum += loss_train.item()
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

    loss_train = loss_train_sum / len(train_loader)
    acc_train = correct_num / len(train_query_edges)

    return loss_train, acc_train.item()


def link_cls_evaluate(model, val_query_edges, test_query_edges, val_labels, test_labels, device, postpro=False):
    model.eval()
    model.base_model.query_edges = val_query_edges
    val_output = model.model_forward(None, device)
    model.base_model.query_edges = test_query_edges
    test_output = model.model_forward(None, device)
    acc_val = accuracy(val_output, val_labels)
    if postpro:
        acc_test, idx = accuracy(test_output, test_labels, postpro)
        auc_test = auc(test_output, test_labels)
        f1_test = macro_f1(test_output, test_labels)
        return acc_val, acc_test, auc_test, f1_test, test_query_edges[idx]
    else:
        acc_test = accuracy(test_output, test_labels)
        auc_test = auc(test_output, test_labels)
        f1_test = macro_f1(test_output, test_labels)
        return acc_val, acc_test, auc_test, f1_test


def link_cls_mini_batch_evaluate(model, val_query_edges, val_loader, test_query_edges, test_loader, val_labels, test_labels, device):
    model.eval()
    correct_num_val, correct_num_test = 0, 0
    for batch in val_loader:
        val_idx = torch.unique(val_query_edges[batch].reshape(-1))
        node_idx_map_dict = {val_idx[i].item(): i for i in range(len(torch.unique(val_query_edges[batch].reshape(-1))))}
        row,col = val_query_edges[batch].T
        row = torch.tensor([node_idx_map_dict[row[i].item()] for i in range(len(row))])
        col = torch.tensor([node_idx_map_dict[col[i].item()] for i in range(len(col))])
        model.base_model.query_edges = torch.stack((row,col)).T
        val_output = model.model_forward(val_idx, device, val_query_edges[batch])
        pred = val_output.max(1)[1].type_as(val_labels)
        correct_num_val += pred.eq(val_labels[batch]).double().sum()
    acc_val = correct_num_val / len(val_query_edges)

    for batch in test_loader:
        test_idx = torch.unique(test_query_edges[batch].reshape(-1))
        node_idx_map_dict = {test_idx[i].item(): i for i in range(len(torch.unique(test_query_edges[batch].reshape(-1))))}
        row,col = test_query_edges[batch].T
        row = torch.tensor([node_idx_map_dict[row[i].item()] for i in range(len(row))])
        col = torch.tensor([node_idx_map_dict[col[i].item()] for i in range(len(col))])
        model.base_model.query_edges = torch.stack((row,col)).T
        test_output = model.model_forward(test_idx, device, test_query_edges[batch])
        pred = test_output.max(1)[1].type_as(test_labels)
        correct_num_test += pred.eq(test_labels[batch]).double().sum()
    acc_test = correct_num_test / len(test_query_edges)

    return acc_val.item(), acc_test.item()


def node_cls_train(model, train_idx, labels, device, optimizer, loss_fn, loss_weight):
    model.train()
    optimizer.zero_grad()
    if loss_weight is not None:
        train_output, contrastive_loss = model.model_forward(train_idx, device, train_flag=1)
        loss_train = loss_fn(train_output, labels[train_idx]) + loss_weight * contrastive_loss
    else:
        train_output = model.model_forward(train_idx, device)
        loss_train = loss_fn(train_output, labels[train_idx])
    acc_train = accuracy(train_output, labels[train_idx])
    loss_train.backward()
    optimizer.step()

    return loss_train.item(), acc_train

def ood_node_cls_train(model, train_idx, labels, device, optimizer, loss_fn, loss_weight, walk_times):
    model.train()
    optimizer.zero_grad()
    acc_trains = []
    if loss_weight is not None:
        train_output, contrastive_loss = model.model_forward(device, train_idx)
        loss_train = loss_fn(train_output, labels[train_idx]) + loss_weight * contrastive_loss
        for _ in range(walk_times-1):
            train_output = model.model_forward(train_idx, device)
            tmp = loss_fn(train_output, labels[train_idx])+ loss_weight * contrastive_loss
            loss_train = torch.cat((loss_train, tmp))
            acc_train = accuracy(train_output, labels[train_idx])
            acc_trains.append(acc_train)
    else:
        #torch.autograd.set_detect_anomaly(True)
        train_output = model.model_forward(device, train_idx)
        loss_train = loss_fn(train_output, labels[train_idx])
        '''
        loss_train.backward()
        optimizer.step()
        acc_train = accuracy(train_output, labels[train_idx])
        return loss_train.item(), acc_train
        '''
        loss_train = loss_train.unsqueeze_(0)
        #print(torch.isnan(train_output).any())
        #print(loss_train)
        for _ in range(walk_times-1):
            train_output = model.model_forward(device, train_idx)
            #print(torch.isnan(train_output).any())
            tmp = loss_fn(train_output, labels[train_idx])
            #print(f"the temperal loss is {tmp}")
            tmp = tmp.unsqueeze_(0)
            loss_train = torch.cat((loss_train, tmp), dim=0)
            acc_train = accuracy(train_output, labels[train_idx])
            acc_trains.append(acc_train)
    acc_trains = np.array(acc_trains)
    loss_train = (1.0 / walk_times)*loss_train.sum()+loss_train.var()
    #print(f"the final loss is {loss_train}")
    loss_train.backward()
    optimizer.step()

    return loss_train.item(), acc_trains.mean()


def unsupervised_node_cls_train(model, device, optimizer, epoch, train_idx, walk_time):
    model.train()
    optimizer.zero_grad()
    #op1, op2 = model.model_forward(device, epoch)
    #loss = model.base_model.loss(op1, op2)
    #print(device, epoch)
    losses = []
    
    batch_num=100
    batch_count=0
    
    for idx in train_idx:
        walks, rw = model.model_forward(device, idx)
        loss = model.loss(walks, rw, device)
        loss = loss.unsqueeze_(0)
        #print(f"The trainset now is {idx}")
        for _ in range(walk_time-1):
            walks, rw = model.model_forward(device, idx)
            tmp = model.loss(walks, rw, device)
            #print(tmp)
            tmp = tmp.unsqueeze_(0)
            #print(tmp)
            #print(loss)
            loss = torch.cat((loss, tmp), dim=0)
        batch_count += 1
        if batch_count % batch_num==0:
            loss = (1.0/walk_time)*loss.sum()+loss.var()
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
            batch_count = 0
            optimizer.zero_grad()
    if batch_count%batch_num!=0:
        loss = (1.0/walk_time)*loss.sum()+loss.var()
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        batch_count = 0
    '''   
    for name, param in model.named_parameters():
        if name=="base_model.gnn1.lins.1.weight":
            print(f"Gradient for {name}: {param.grad}")
    '''    

    return losses

def unsupervised_node_cls_train_v2(model, device, optimizer, epoch, train_idx, walk_time):
    model.train()
    optimizer.zero_grad()
    loss = model.model_forward(device, train_idx, walk_time)
    loss = (1.0/loss.size(0))*loss.sum()+loss.var()
    loss.backward()
    optimizer.step()
    '''   
    for name, param in model.named_parameters():
        if name=="base_model.gnn1.lins.1.weight":
            print(f"Gradient for {name}: {param.grad}")
    '''    

    return loss.item()

def unsupervised_node_cls_mini_batch_train_v2(model, device, optimizer, epoch, train_idx, train_loader, walk_time):
    model.train()
    loss_avg = 0
    batch_num = 0
    for batch in train_loader:
        optimizer.zero_grad()
        #print(train_idx.size(0))
        #print(batch.size(0))
        #print("m0")
        loss = model.model_forward(device, batch, walk_time)
        #print("m1")
        loss = (1.0/loss.size(0))*loss.sum()+loss.var()
        loss_avg += loss.item()
        #print("m2")
        loss.backward()
        optimizer.step()
        batch_num += 1
        print(batch_num)
        
    loss_avg /= len(train_loader)
    return loss_avg

def unsupervised_node_cls_evaluate(model, device, optimizer,  val_idx, labels):
    model.eval()
    #op1, op2 = model.model_forward(device, epoch)
    #loss = model.base_model.loss(op1, op2)
    #print(device, epoch)
    losses = []
    for idx in val_idx:
        #print(f"The trainset now is {idx}")
        walks, rw = model.model_forward(device, idx)
        loss = model.loss(walks, rw, device)
        print(f"The sampled random walks of node {idx} are {walks}")
        print(f"The labels of the random walk are {labels[walks.long()]}")
        losses.append(loss.item())

    return losses

def unsupervised_node_cls_evaluate_v2(model, device, optimizer,  val_idx, labels):
    model.eval()
    losses = []
    for idx in val_idx:
        if model.base_model.graph_a.neighbors(idx.item()) is None:
            continue
        walks, rw = model.model_forward(device, idx, 1)
        print(f"The sampled random walks of node {idx} are {walks}")
        print(f"The labels of the random walk are {labels[walks.long()]}")
        loss = model.base_model.loss(walks, rw, device)
        losses.append(loss.item())
    return losses

def node_cls_mini_batch_train(model, train_idx, train_loader, labels, device, optimizer, loss_fn, loss_weight):
    model.train()
    correct_num = 0
    loss_train_sum = 0.
    for batch in train_loader:
        if loss_weight is not None:
            train_output, contrastive_loss = model.model_forward(train_idx, device, train_flag=1)
            loss_train = loss_fn(train_output, labels[train_idx]) + loss_weight * contrastive_loss
        else:
            train_output = model.model_forward(train_idx, device)
            loss_train = loss_fn(train_output, labels[train_idx])
        pred = train_output.max(1)[1].type_as(labels)
        correct_num += pred.eq(labels[batch]).double().sum()
        loss_train_sum += loss_train.item()
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

    loss_train = loss_train_sum / len(train_loader)
    acc_train = correct_num / len(train_idx)

    return loss_train, acc_train.item()


def node_cls_evaluate(model, val_idx, test_idx, labels, device, postpro):
    model.eval()
    val_output = model.model_forward(idx=val_idx, device=device)
    test_output = model.model_forward(idx=test_idx, device=device)
    acc_val = accuracy(val_output, labels[val_idx])
    if postpro:
        acc_test, idx = accuracy(test_output, labels[test_idx], postpro)
        return acc_val, acc_test, test_idx[idx]
    else:
        acc_test = accuracy(test_output, labels[test_idx], postpro)
        return acc_val, acc_test

'''
def unsupervised_node_cls_evaluate(model, x, train_idx, val_idx, test_idx, loss_fn, labels, optimizer):
    model.train()
    optimizer.zero_grad()
    output = model.test_model(x)
    loss_train = loss_fn(output[train_idx], labels[train_idx])
    acc_train = accuracy(output[train_idx], labels[train_idx])
    loss_train.backward()
    optimizer.step()

    model.eval()
    output = model.test_model(x)
    acc_val = accuracy(output[val_idx], labels[val_idx])
    acc_test = accuracy(output[test_idx], labels[test_idx])

    return loss_train.item(), acc_train, acc_val, acc_test
'''

def node_cls_mini_batch_evaluate(model, val_idx, val_loader, test_idx, test_loader, labels, device):
    model.eval()
    correct_num_val, correct_num_test = 0, 0
    for batch in val_loader:
        val_output = model.model_forward(batch, device)
        pred = val_output.max(1)[1].type_as(labels)
        correct_num_val += pred.eq(labels[batch]).double().sum()
    acc_val = correct_num_val / len(val_idx)

    for batch in test_loader:
        test_output = model.model_forward(batch, device)
        pred = test_output.max(1)[1].type_as(labels)
        correct_num_test += pred.eq(labels[batch]).double().sum()
    acc_test = correct_num_test / len(test_idx)

    return acc_val.item(), acc_test.item()

