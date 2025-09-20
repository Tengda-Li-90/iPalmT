 #python pal_running.py -i ./Dataset/example_pal.fasta -o ./result -g cpu

import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from process_data import read_fasta_data        # Modified: local import
from data_loader import EnzymeDataset           # Modified: local import
from utils import argument_parser               # Modified: local import
from models import iPalmT                  # Modified: local import


if __name__ == '__main__':
    parser = argument_parser()
    options = parser.parse_args()

    device = torch.device(options.gpu if torch.cuda.is_available() else 'cpu')
    num_cpu = options.cpu_num
    batch_size = options.batch_size

    output_dir = options.output_dir
    checkpt_file = options.checkpoint
    seq_file = options.seq_file

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    torch.set_num_threads(num_cpu)

    # 1. 读序列
    protein_seqs, seq_ids = read_fasta_data(seq_file)

    # 2. 伪标签（推断时不需要真实标签）
    pseudo_labels = np.zeros(len(protein_seqs), dtype=np.float32)

    dataset = EnzymeDataset(protein_seqs, pseudo_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_cpu)

    # 3. 加载模型 & 权重
    model = iPalmT()                        # Modified: 使用默认 in_channels=1, out_features=1
    model.to(device)
    ckpt = torch.load(checkpt_file, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])   # Modified: match your training.pt key
    model.eval()

    # 4. 推断并收集 score
    all_scores = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device).float()
            logits = model(x)                   # [B]
            probs = torch.sigmoid(logits)       # 转成概率
            all_scores.append(probs.cpu().numpy())
    scores = np.concatenate(all_scores, axis=0)     # shape (N,)

    # 5. 写输出
    cutoff = 0.5
    out_path = os.path.join(output_dir, 'prediction_result.txt')
    with open(out_path, 'w') as fp:
        fp.write('sequence_ID\tprediction\tscore\n')
        for seq_id, score in zip(seq_ids, scores):
            tf_flag = bool(score > cutoff)
            fp.write(f'{seq_id}\t{tf_flag}\t{score:.4f}\n')

    print(f"Inference done. Results saved to {out_path}")
