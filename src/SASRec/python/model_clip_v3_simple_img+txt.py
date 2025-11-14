import numpy as np
import torch


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)
        return outputs


class SASRec(torch.nn.Module):
    def __init__(self, user_num, item_num, args, clip_embeddings=None):
        super(SASRec, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.norm_first = args.norm_first
        self.use_clip = args.use_clip

        # ID embeddings (always used)
        self.item_emb = torch.nn.Embedding(self.item_num+1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.maxlen+1, args.hidden_units, padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        # CLIP embeddings (ONLY for scoring, not in sequence)
        if self.use_clip and clip_embeddings is not None:
            print("Initializing CLIP for candidate scoring only...")
            clip_dim = clip_embeddings.shape[1]
            
            # Store CLIP embeddings as frozen
            self.clip_emb = torch.nn.Embedding.from_pretrained(
                torch.FloatTensor(clip_embeddings),
                freeze=True,
                padding_idx=0
            )
            
            # Projection for CLIP (handles any dimension: 512, 1024, etc.)
            if clip_dim == 512:
                # Single modality (text OR image)
                self.clip_projection = torch.nn.Linear(clip_dim, args.hidden_units, bias=False)
            elif clip_dim == 1024:
                # Concatenated modalities (text + image)
                # Use bottleneck to compress
                self.clip_projection = torch.nn.Sequential(
                    torch.nn.Linear(1024, 256),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.3),
                    torch.nn.Linear(256, args.hidden_units)
                )
            else:
                # Generic: any dimension
                self.clip_projection = torch.nn.Linear(clip_dim, args.hidden_units, bias=False)
            
            # Learnable weight for combining collaborative and content scores
            # Alpha closer to 1.0 = more collaborative, closer to 0.0 = more content
            self.alpha = torch.nn.Parameter(torch.tensor(0.9))
            
            print(f"✓ CLIP embeddings: {clip_embeddings.shape}")
            print(f"✓ Projection: {clip_dim} -> {args.hidden_units}")
            print(f"✓ Alpha initialized: {self.alpha.item():.3f} (0=content, 1=collaborative)")
        else:
            self.clip_emb = None
            self.clip_projection = None
            self.alpha = None

        # Transformer layers
        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()
        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = torch.nn.MultiheadAttention(args.hidden_units,
                                                          args.num_heads,
                                                          args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    def log2feats(self, log_seqs):
        """Use ONLY ID embeddings in the sequence (no CLIP)."""
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.item_emb.embedding_dim ** 0.5
        
        poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])
        poss *= (log_seqs != 0)
        seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))
        seqs = self.emb_dropout(seqs)

        tl = seqs.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)
            if self.norm_first:
                x = self.attention_layernorms[i](seqs)
                mha_outputs, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
                seqs = seqs + mha_outputs
                seqs = torch.transpose(seqs, 0, 1)
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                mha_outputs, _ = self.attention_layers[i](seqs, seqs, seqs, attn_mask=attention_mask)
                seqs = self.attention_layernorms[i](seqs + mha_outputs)
                seqs = torch.transpose(seqs, 0, 1)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        log_feats = self.last_layernorm(seqs)
        return log_feats

    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs):
        """Training: use ID embeddings only."""
        log_feats = self.log2feats(log_seqs)
        
        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        return pos_logits, neg_logits

    def predict(self, user_ids, log_seqs, item_indices):
        """
        Prediction: combine collaborative score with CLIP content score.
        
        Score = α * collaborative_score + (1-α) * content_score
        """
        log_feats = self.log2feats(log_seqs)
        final_feat = log_feats[:, -1, :]  # (batch, hidden)

        # Collaborative score (ID-based)
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))  # (batch, items, hidden)
        collab_logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)  # (batch, items)

        # If CLIP enabled, add content score
        if self.use_clip and self.clip_emb is not None:
            clip_embs = self.clip_emb(torch.LongTensor(item_indices).to(self.dev))  # (batch, items, clip_dim)
            clip_projected = self.clip_projection(clip_embs)  # (batch, items, hidden)
            content_logits = clip_projected.matmul(final_feat.unsqueeze(-1)).squeeze(-1)  # (batch, items)
            
            # Combine with learned weight
            alpha = torch.sigmoid(self.alpha)
            logits = alpha * collab_logits + (1 - alpha) * content_logits
        else:
            logits = collab_logits

        return logits
    
    def get_alpha_value(self):
        """Helper to monitor alpha during training."""
        if self.alpha is not None:
            return torch.sigmoid(self.alpha).item()
        return None
