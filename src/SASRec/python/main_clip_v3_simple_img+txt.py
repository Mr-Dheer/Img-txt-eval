import os
import time
import torch
import argparse
import numpy as np

from model_clip_v3_simple import SASRec
from utils import *

def str2bool(s):
    if s not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s == 'true'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
parser.add_argument('--train_dir', required=True)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=0.001, type=float)
parser.add_argument('--maxlen', default=200, type=int)
parser.add_argument('--hidden_units', default=50, type=int)
parser.add_argument('--num_blocks', default=2, type=int)
parser.add_argument('--num_epochs', default=1000, type=int)
parser.add_argument('--num_heads', default=1, type=int)
parser.add_argument('--dropout_rate', default=0.2, type=float)
parser.add_argument('--l2_emb', default=0.0, type=float)
parser.add_argument('--device', default='cuda', type=str)
parser.add_argument('--inference_only', default=False, type=str2bool)
parser.add_argument('--state_dict_path', default=None, type=str)
parser.add_argument('--norm_first', action='store_true', default=False)

# CLIP-related arguments
parser.add_argument('--use_clip', action='store_true', default=False,
                    help='Whether to use CLIP embeddings')
parser.add_argument('--clip_embeddings_path', default=None, type=str,
                    help='Path to aligned CLIP embeddings (.npy file)')

args = parser.parse_args()

# Create output directory
if not os.path.isdir(args.dataset + '_' + args.train_dir):
    os.makedirs(args.dataset + '_' + args.train_dir)
    
# Save arguments
with open(os.path.join(args.dataset + '_' + args.train_dir, 'args.txt'), 'w') as f:
    f.write('\n'.join([str(k) + ',' + str(v) for k, v in sorted(vars(args).items(), key=lambda x: x[0])]))
f.close()

if __name__ == '__main__':

    # Build user-item index
    u2i_index, i2u_index = build_index(args.dataset)
    
    # Load dataset
    dataset = data_partition(args.dataset)
    [user_train, user_valid, user_test, usernum, itemnum] = dataset
    
    num_batch = (len(user_train) - 1) // args.batch_size + 1
    cc = 0.0
    for u in user_train:
        cc += len(user_train[u])
    print('average sequence length: %.2f' % (cc / len(user_train)))
    
    # ========================================================================
    # Load CLIP embeddings if enabled
    # ========================================================================
    clip_embeddings = None
    if args.use_clip:
        if args.clip_embeddings_path is None:
            raise ValueError("--clip_embeddings_path must be provided when --use_clip is enabled")
        
        print(f"\nLoading CLIP embeddings from: {args.clip_embeddings_path}")
        clip_embeddings = np.load(args.clip_embeddings_path)
        print(f"CLIP embeddings shape: {clip_embeddings.shape}")
        print(f"Expected shape: ({itemnum + 1}, clip_dim)")
        
        if clip_embeddings.shape[0] != itemnum + 1:
            raise ValueError(
                f"CLIP embeddings size mismatch! "
                f"Expected {itemnum + 1} items (including padding), "
                f"got {clip_embeddings.shape[0]}"
            )
        
        print("✓ CLIP embeddings loaded successfully\n")
    else:
        print("\n⚠ Training without CLIP embeddings (ID-only baseline)\n")
    
    # ========================================================================
    # Initialize model
    # ========================================================================
    f = open(os.path.join(args.dataset + '_' + args.train_dir, 'log.txt'), 'w')
    f.write('epoch (val_ndcg, val_hr) (test_ndcg, test_hr)\n')
    
    sampler = WarpSampler(user_train, usernum, itemnum, batch_size=args.batch_size, maxlen=args.maxlen, n_workers=3)
    
    # Create model with optional CLIP embeddings
    model = SASRec(usernum, itemnum, args, clip_embeddings=clip_embeddings).to(args.device)
    
    # Initialize parameters
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except:
            pass  # Ignore failed initializations (e.g., 1D params)

    # Set padding embeddings to zero
    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    
    # Re-initialize alpha to high value after xavier init
    if model.alpha is not None:
        model.alpha.data = torch.tensor(2.0)  # sigmoid(2.0) ≈ 0.88 = strong collaborative bias
    
    model.train()
    
    # ========================================================================
    # Load checkpoint if provided
    # ========================================================================
    epoch_start_idx = 1
    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6:]
            epoch_start_idx = int(tail[:tail.find('.')]) + 1
            print(f"✓ Loaded checkpoint from epoch {epoch_start_idx - 1}")
        except Exception as e:
            print(f'Failed loading state_dicts: {e}')
            print(f'File path: {args.state_dict_path}')
            import pdb; pdb.set_trace()
    
    # ========================================================================
    # Inference only mode
    # ========================================================================
    if args.inference_only:
        model.eval()
        t_test = evaluate(model, dataset, args)
        print('test (NDCG@10: %.4f, HR@10: %.4f)' % (t_test[0], t_test[1]))
        exit(0)
    
    # ========================================================================
    # Training
    # ========================================================================
    bce_criterion = torch.nn.BCEWithLogitsLoss()
    adam_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        if args.inference_only: 
            break
            
        for step in range(num_batch):
            u, seq, pos, neg = sampler.next_batch()
            u, seq, pos, neg = np.array(u), np.array(seq), np.array(pos), np.array(neg)
            
            pos_logits, neg_logits = model(u, seq, pos, neg)
            pos_labels = torch.ones(pos_logits.shape, device=args.device)
            neg_labels = torch.zeros(neg_logits.shape, device=args.device)
            
            adam_optimizer.zero_grad()
            indices = np.where(pos != 0)
            loss = bce_criterion(pos_logits[indices], pos_labels[indices])
            loss += bce_criterion(neg_logits[indices], neg_labels[indices])
            
            # L2 regularization on ID embeddings
            for param in model.item_emb.parameters(): 
                loss += args.l2_emb * torch.sum(param ** 2)
            
            # L2 regularization on CLIP projection if used
            if args.use_clip and model.clip_projection is not None:
                for param in model.clip_projection.parameters():
                    loss += args.l2_emb * torch.sum(param ** 2)
            
            loss.backward()
            adam_optimizer.step()
            
            if step % 100 == 0:
                alpha_str = ""
                if model.alpha is not None:
                    alpha_val = model.get_alpha_value()
                    alpha_str = f", alpha={alpha_val:.4f}"
                print("loss in epoch {} iteration {}: {:.4f}{}".format(
                    epoch, step, loss.item(), alpha_str))

        # ====================================================================
        # Evaluation
        # ====================================================================
        if epoch % 20 == 0:
            model.eval()
            t1 = time.time() - t0
            T += t1
            print('Evaluating', end='')
            t_test = evaluate(model, dataset, args)
            t_valid = evaluate_valid(model, dataset, args)
            
            alpha_info = ""
            if model.alpha is not None:
                alpha_val = model.get_alpha_value()
                alpha_info = f", alpha={alpha_val:.4f}"
            
            print('epoch:%d, time: %f(s), valid (NDCG@10: %.4f, HR@10: %.4f), test (NDCG@10: %.4f, HR@10: %.4f)%s'
                    % (epoch, T, t_valid[0], t_valid[1], t_test[0], t_test[1], alpha_info))

            # Save best model
            if t_valid[0] > best_val_ndcg or t_valid[1] > best_val_hr or t_test[0] > best_test_ndcg or t_test[1] > best_test_hr:
                best_val_ndcg = max(t_valid[0], best_val_ndcg)
                best_val_hr = max(t_valid[1], best_val_hr)
                best_test_ndcg = max(t_test[0], best_test_ndcg)
                best_test_hr = max(t_test[1], best_test_hr)
                
                folder = args.dataset + '_' + args.train_dir
                fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}'
                if args.use_clip:
                    fname += '.clip'
                fname += '.pth'
                fname = fname.format(epoch, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
                torch.save(model.state_dict(), os.path.join(folder, fname))

            f.write(str(epoch) + ' ' + str(t_valid) + ' ' + str(t_test) + '\n')
            f.flush()
            t0 = time.time()
            model.train()
    
        # Save final model
        if epoch == args.num_epochs:
            folder = args.dataset + '_' + args.train_dir
            fname = 'SASRec.epoch={}.lr={}.layer={}.head={}.hidden={}.maxlen={}'
            if args.use_clip:
                fname += '.clip'
            fname += '.pth'
            fname = fname.format(args.num_epochs, args.lr, args.num_blocks, args.num_heads, args.hidden_units, args.maxlen)
            torch.save(model.state_dict(), os.path.join(folder, fname))
    
    f.close()
    sampler.close()
    print("Done")
    
    print("\n" + "="*60)
    print("Training Summary:")
    print("="*60)
    print(f"Best validation NDCG@10: {best_val_ndcg:.4f}")
    print(f"Best validation HR@10: {best_val_hr:.4f}")
    print(f"Best test NDCG@10: {best_test_ndcg:.4f}")
    print(f"Best test HR@10: {best_test_hr:.4f}")
    if model.alpha is not None:
        print(f"Final alpha value: {model.get_alpha_value():.4f} (1=collab, 0=content)")
    print("="*60)
