import argparse
import torch
from models.Preprocess_Gpt2 import Model

from data_provider.data_loader import Dataset_Preprocess
from torch.utils.data import DataLoader

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AutoTimes Preprocess')
    parser.add_argument('--gpu', type=int, default=0, help='gpu id')
    parser.add_argument('--llm_ckp_dir', type=str, 
                        default='/home/home_new/qsmx/.cache/modelscope/hub/models/AI-ModelScope/gpt2', 
                        help='llm checkpoints dir')
    parser.add_argument('--dataset', type=str, default='DYG_target1', 
                        help='dataset to preprocess, options:[ETTh1, electricity, weather, traffic, DYG_target1, DYG_source1, DYG_new_sub2, IndPensim]')
    args = parser.parse_args()
    print(args.dataset)
    
    model = Model(args)

    seq_len = 672
    label_len = 576
    pred_len = 96

    assert args.dataset in ['ETTh1', 'electricity', 'weather', 'traffic', 'DYG_target1','DYG_source1', 'DYG_new_sub2', 'IndPensim'], \
        "Dataset must be one of [ETTh1, electricity, weather, traffic, DYG_target1, DYG_source1, DYG_new_sub2, IndPensim]"
    if args.dataset == 'ETTh1':
        data_set = Dataset_Preprocess(
            root_path='./dataset/ETT-small/',
            data_path='ETTh1.csv',
            size=[seq_len, label_len, pred_len])
    elif args.dataset == 'electricity':
        data_set = Dataset_Preprocess(
            root_path='./dataset/electricity/',
            data_path='electricity.csv',
            size=[seq_len, label_len, pred_len])
    elif args.dataset == 'weather':
        data_set = Dataset_Preprocess(
            root_path='./dataset/weather/',
            data_path='weather.csv',
            size=[seq_len, label_len, pred_len])
    elif args.dataset == 'traffic':
        data_set = Dataset_Preprocess(
            root_path='./dataset/traffic/',
            data_path='traffic.csv',
            size=[seq_len, label_len, pred_len])
    elif args.dataset == 'DYG_target1':
        data_set = Dataset_Preprocess(
            root_path='./dataset/DYG_target1/',
            data_path='DYG_target1.csv',
            size=[seq_len, label_len, pred_len])  
    elif args.dataset == 'DYG_source1':
        data_set = Dataset_Preprocess(
            root_path='./dataset/DYG_source1/',
            data_path='DYG_source1.csv',
            size=[seq_len, label_len, pred_len])    
    elif args.dataset == 'IndPensim':
        data_set = Dataset_Preprocess(
            root_path='./dataset/IndPensim/',
            data_path='IndPensim.csv',
            size=[seq_len, label_len, pred_len])

    data_loader = DataLoader(
        data_set,
        batch_size=128,
        shuffle=False,
    )

    from tqdm import tqdm
    print(len(data_set.data_stamp))
    print(data_set.tot_len)
    save_dir_path =  f'./dataset/{args.dataset}'
    output_list = []
    for idx, data in tqdm(enumerate(data_loader)):
        output = model(data)
        output_list.append(output.detach().cpu())
    result = torch.cat(output_list, dim=0)
    print(result.shape)
    torch.save(result, save_dir_path + f'/{args.dataset}.pt')
