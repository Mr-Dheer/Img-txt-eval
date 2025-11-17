

# DataSet

## SASRec - recbole -  Amazon_ALL_Beauty(2023)
10 Nov 14:46    INFO  best valid : OrderedDict([('recall@10', 0.0316), ('mrr@10', 0.011), ('ndcg@10', 0.0158), ('hit@10', 0.0316), ('precision@10', 0.0032)])
10 Nov 14:46    INFO  test result: OrderedDict([('recall@10', 0.0291), ('mrr@10', 0.0117), ('ndcg@10', 0.0159), ('hit@10', 0.0291), ('precision@10', 0.0029)])

## LightGCN - recbole - Amazon_All_Beauty(2023)
10 Nov 15:09    INFO  best valid : OrderedDict([('recall@10', 0.0044), ('mrr@10', 0.0022), ('ndcg@10', 0.0027), ('hit@10', 0.0049), ('precision@10', 0.0005)])
10 Nov 15:09    INFO  test result: OrderedDict([('recall@10', 0.005), ('mrr@10', 0.002), ('ndcg@10', 0.0027), ('hit@10', 0.0051), ('precision@10', 0.0005)])

## SASRec - recbole - ml-1m
10 Nov 20:37    INFO  best valid : OrderedDict([('recall@10', 0.8361), ('ndcg@10', 0.6359), ('hit@10', 0.8361)])
10 Nov 20:37    INFO  test result: OrderedDict([('recall@10', 0.8046), ('ndcg@10', 0.6062), ('hit@10', 0.8046)])

## SASRec - github - ml-1m
 test (NDCG@10: 0.5940, HR@10: 0.8217)

# SASRec - github - Beauty(2018)
test (NDCG@10: 0.2943, HR@10: 0.4415)

## SASRec - github - Magazine(2018)
test (NDCG@10: 0.3002, HR@10: 0.4660)

## SASRec - github - All_Beauty(2023)
- test (NDCG@10: 0.2482, HR@10: 0.3442)

=== PASS 1 STATS (before joint filter) ===
Raw lines: 701528
Valid interactions (uid+asin+time+rating): 701528
Total users (valid): 631986
Users with >= 5 interactions: 1620 (0.26%)
Total items (valid): 115709
Items with >= 5 interactions: 28344 (24.50%)
Total interactions (valid): 701528

=== FINAL STATS (after joint filter) ===
Kept users: 1601
Kept items: 4136
Kept interactions: 11266 (1.61% of valid)
Avg seq len: 7.04
Median seq len: 5.00
Max seq len: 117


## SASRec - github - All_Beauty(2018)
- test (NDCG@10: 0.6583, HR@10: 0.6776)
=== 2018 PASS 1 STATS (before joint filter) ===
Raw lines: 371345
Valid interactions: 371345
Total users (valid): 324038
Users with >= 5 interactions: 1398 (0.43%)
Total items (valid): 32586
Items with >= 5 interactions: 8863 (27.20%)
Total interactions (valid): 371345

=== 2018 FINAL STATS (after joint filter) ===
Kept users: 1395
Kept items: 1255
Kept interactions: 7515 (2.02% of valid)
Avg seq len: 5.39
Median seq len: 5.00
Max seq len: 18

=======================================================================================================================================================================
=======================================================================================================================================================================

==========================================

## 2023 Amazon Review All_Beauty 0 Cores dataSplit from the original github repo
Evaluating..epoch:1000, time: 34931.992986(s), valid (NDCG@10: 0.9937, HR@10: 1.0000), test (NDCG@10: 0.3190, HR@10: 0.4846)

=======================================================================================================================================================================
=======================================================================================================================================================================

# SASRec + CLIP Multimodal Recommendation: Results Summary

**Dataset:** Amazon All_Beauty  
**Date:** November 2025  
**Models:** SASRec with CLIP text and image embeddings

---

## 📊 Complete Results Table

| Experiment | Test NDCG@10 | Test HR@10 | vs Tuned Baseline | vs Original SASRec |
|------------|--------------|------------|-------------------|-------------------|
| **Original SASRec (maxlen=200)** | 0.2482 | 0.3442 | - | - |
| **Tuned Baseline (maxlen=50)** | **0.2594** | **0.3806** | - | **+4.5%** |
| **+ Text (100% text, 0% images)** | **0.2640** | 0.3810 | **+1.9%** | **+6.4%** |
| **+ 50-50 Fusion (50% text, 50% images)** | **0.2623** | **0.3868** | **+1.1%** | **+5.7%** |
| **+ 30-70 Fusion (30% text, 70% images)** | 0.2569 | 0.3752 | -1.0% | +3.5% |
| **+ Concatenation [text; images]** | 0.2555 | 0.3690 | -1.5% | +2.9% |
| **+ 70-30 Fusion (70% text, 30% images)** | 0.2545 | 0.3713 | -1.9% | +2.5% |
| **+ Images (0% text, 100% images)** | 0.2542 | 0.3620 | -2.0% | +2.4% |

### CLIP Embeddings:
- **Model**: `openai/clip-vit-base-patch32`
- **Text dimension**: 512
- **Image dimension**: 512
- **Extraction**: Pre-computed and cached

### Hyperparameters:
```
maxlen=50 (vs 200 in original)
hidden_units=50
num_blocks=2
num_heads=1 (baseline), 2 (multimodal)
learning_rate=0.001
batch_size=128
dropout_rate=0.2 (baseline), 0.3 (multimodal)
epochs=200
```
### Architecture:
- **Fusion strategy**: Late fusion
- **Projection**: Linear layer (512 → 50)
- **Learned gate (alpha)**: ~0.88 (favors collaborative signal)
- **Combination**: h(i) = ID_emb(i) + alpha * projection(CLIP_emb(i))
