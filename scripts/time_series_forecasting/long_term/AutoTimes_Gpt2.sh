#!/bin/bash
model_name=AutoTimes_Gpt2
llm_ckp_dir="/home/home_new/qsmx/.cache/modelscope/hub/models/AI-ModelScope/gpt2"
seq_len=672
label_len=576
token_len=96
learning_rate=0.0005
train_epochs=100
tmax=10
gpu=1

echo "=================================================================="
echo "  🚀 Start Training & LTSF Testing Model: $model_name"
echo "=================================================================="

echo -e "\n>>> [1/3] Processing Dataset: IndPensim..."
root_path='./dataset/IndPensim/'
data_path='IndPensim.csv'
data_name='IndPensim'
model_id="IndPensim_${seq_len}_${token_len}"
enc_in=8
batch_size=256

# 动态生成 checkpoint 的文件夹名称 (对齐 TSLib 自动命名规则)
test_dir_1="long_term_forecast_${model_id}_${model_name}_${data_name}_sl${seq_len}_ll${label_len}_tl${token_len}_lr${learning_rate}_bt${batch_size}_wd0_hd256_hl0_cosTrue_mixTrue_test_0"

# 1. 训练模型
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path $root_path \
  --data_path $data_path \
  --model_id $model_id \
  --model $model_name \
  --data $data_name \
  --llm_ckp_dir $llm_ckp_dir \
  --enc_in $enc_in \
  --seq_len $seq_len \
  --label_len $label_len \
  --token_len $token_len \
  --test_seq_len $seq_len \
  --test_label_len $label_len \
  --test_pred_len $token_len \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --mlp_hidden_layers 0 \
  --train_epochs $train_epochs \
  --use_amp \
  --gpu $gpu \
  --cosine \
  --tmax $tmax \
  --mix_embeds \
  --drop_last

for test_pred_len in 96 192 
do
  echo "--> Testing IndPensim | Pred Len: $test_pred_len"
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 0 \
    --root_path $root_path \
    --data_path $data_path \
    --model_id $model_id \
    --model $model_name \
    --data $data_name \
    --llm_ckp_dir $llm_ckp_dir \
    --enc_in $enc_in \
    --seq_len $seq_len \
    --label_len $label_len \
    --token_len $token_len \
    --test_seq_len $seq_len \
    --test_label_len $label_len \
    --test_pred_len $test_pred_len \
    --batch_size $batch_size \
    --learning_rate $learning_rate \
    --mlp_hidden_layers 0 \
    --use_amp \
    --gpu $gpu \
    --cosine \
    --tmax $tmax \
    --mix_embeds \
    --drop_last \
    --test_dir $test_dir_1
done

# echo -e "\n>>> [2/3] Processing Dataset: DYG_new_sub1..."
# data_name='custom'
# target='nn'
# model_id="DYG_new_sub1_${seq_len}_${token_len}"
# enc_in=3
# batch_size=256 

# test_dir_2="long_term_forecast_${model_id}_${model_name}_${data_name}_sl${seq_len}_ll${label_len}_tl${token_len}_lr${learning_rate}_bt${batch_size}_wd0_hd256_hl0_cosTrue_mixTrue_test_0"

# python -u run.py \
#   --task_name long_term_forecast \
#   --is_training 1 \
#   --root_path ./dataset/DYG_new_sub1/ \
#   --data_path DYG_new_sub1.csv \
#   --model_id $model_id \
#   --model $model_name \
#   --data $data_name \
#   --llm_ckp_dir $llm_ckp_dir \
#   --enc_in $enc_in \
#   --seq_len $seq_len \
#   --label_len $label_len \
#   --token_len $token_len \
#   --test_seq_len $seq_len \
#   --test_label_len $label_len \
#   --test_pred_len $token_len \
#   --batch_size $batch_size \
#   --learning_rate $learning_rate \
#   --mlp_hidden_layers 0 \
#   --train_epochs $train_epochs \
#   --use_amp \
#   --gpu $gpu \
#   --cosine \
#   --tmax $tmax \
#   --mix_embeds \
#   --drop_last

# for test_pred_len in 96 192 
# do
#   echo "--> Testing DYG_new_sub1 | Pred Len: $test_pred_len"
#   python -u run.py \
#     --task_name long_term_forecast \
#     --is_training 0 \
#     --root_path ./dataset/DYG_new_sub1/ \
#     --data_path DYG_new_sub1.csv \
#     --model_id $model_id \
#     --model $model_name \
#     --data $data_name \
#     --llm_ckp_dir $llm_ckp_dir \
#     --enc_in $enc_in \
#     --seq_len $seq_len \
#     --label_len $label_len \
#     --token_len $token_len \
#     --test_seq_len $seq_len \
#     --test_label_len $label_len \
#     --test_pred_len $test_pred_len \
#     --batch_size $batch_size \
#     --learning_rate $learning_rate \
#     --mlp_hidden_layers 0 \
#     --use_amp \
#     --gpu $gpu \
#     --cosine \
#     --tmax $tmax \
#     --mix_embeds \
#     --drop_last \
#     --test_dir $test_dir_2
# done


# echo -e "\n>>> [3/3] Processing Dataset: DYG_new_sub2..."
# data_name='custom'
# target='hx'
# model_id="DYG_new_sub2_${seq_len}_${token_len}"
# enc_in=3
# batch_size=256 

# test_dir_3="long_term_forecast_${model_id}_${model_name}_${data_name}_sl${seq_len}_ll${label_len}_tl${token_len}_lr${learning_rate}_bt${batch_size}_wd0_hd256_hl0_cosTrue_mixTrue_test_0"

# # 1. 训练模型
# python -u run.py \
#   --task_name long_term_forecast \
#   --is_training 1 \
#   --root_path ./dataset/DYG_new_sub2/ \
#   --data_path DYG_new_sub2.csv \
#   --model_id $model_id \
#   --model $model_name \
#   --data $data_name \
#   --llm_ckp_dir $llm_ckp_dir \
#   --enc_in $enc_in \
#   --seq_len $seq_len \
#   --label_len $label_len \
#   --token_len $token_len \
#   --test_seq_len $seq_len \
#   --test_label_len $label_len \
#   --test_pred_len $token_len \
#   --batch_size $batch_size \
#   --learning_rate $learning_rate \
#   --mlp_hidden_layers 0 \
#   --train_epochs $train_epochs \
#   --use_amp \
#   --gpu $gpu \
#   --cosine \
#   --tmax $tmax \
#   --mix_embeds \
#   --drop_last

# for test_pred_len in 96 192 
# do
#   echo "--> Testing DYG_new_sub2 | Pred Len: $test_pred_len"
#   python -u run.py \
#     --task_name long_term_forecast \
#     --is_training 0 \
#     --root_path ./dataset/DYG_new_sub2/ \
#     --data_path DYG_new_sub2.csv \
#     --model_id $model_id \
#     --model $model_name \
#     --data $data_name \
#     --llm_ckp_dir $llm_ckp_dir \
#     --enc_in $enc_in \
#     --seq_len $seq_len \
#     --label_len $label_len \
#     --token_len $token_len \
#     --test_seq_len $seq_len \
#     --test_label_len $label_len \
#     --test_pred_len $test_pred_len \
#     --batch_size $batch_size \
#     --learning_rate $learning_rate \
#     --mlp_hidden_layers 0 \
#     --use_amp \
#     --gpu $gpu \
#     --cosine \
#     --tmax $tmax \
#     --mix_embeds \
#     --drop_last \
#     --test_dir $test_dir_3
# done

# echo "=================================================================="
# echo "  🎉 All AutoTimes LTSF experiments finished successfully!"
# echo "=================================================================="