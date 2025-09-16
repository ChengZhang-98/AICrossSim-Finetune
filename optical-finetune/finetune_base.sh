# finetuning script for bert/roberta on GLUE tasks

# =================================================================================================
# Cache directory for storing the model
export CACHE_DIR="/data/models/cheng"
export DATA_CACHE_DIR="/data/datasets"

# Output_dir of the finetuned model
export prefix="/home/zz7522/Projects/aicorsssim-roberta/optical-finetune/output"


# Training parameters
export BATCH_SIZE=16

# single task
export USE_SINGLE_TASK=false
export MODEL_NAME="FacebookAI/roberta-base"
export TASK_NAME="mrpc"
# export LR=1e-5

# multi-task
# export TASK_LIST="cola stsb rte sst2 qqp"
export TASK_LIST="stsb"
export LR_LIST="1e-3"

# push to hub
export PUSH_TO_HUB=false
# =================================================================================================

function finetune(){
    TASK_NAME=$1
    MODEL_NAME=$2
    export RUN_NAME="ft_"$TASK_NAME"_"$LR

    python -u -m torch.distributed.launch --master_port=14402 --nproc_per_node=1 --nnodes=1 --node_rank=0 --use_env \
    run_glue.py \
        --seed 42 \
        --model_name_or_path $MODEL_NAME \
        --task_name $TASK_NAME \
        --save_strategy best \
        --save_total_limit 2 \
        --eval_strategy epoch \
        --metric_for_best_model $BEST_METRIC \
        --load_best_model_at_end \
        --cache_dir $CACHE_DIR \
        --data_cache_dir $DATA_CACHE_DIR \
        --do_train \
        --do_eval \
        --fp16 \
        --ddp_timeout 180000 \
        --max_seq_length 512 \
        --per_device_train_batch_size $BATCH_SIZE \
        --per_device_eval_batch_size $BATCH_SIZE \
        --learning_rate $LR \
        --num_train_epochs 10 \
        --output_dir $OUTPUT_DIR \
        --report_to wandb \
        --run_name $RUN_NAME \
        --wandb-tags "$TASK_NAME $LR"  \
        --transform_config "./transform_cfg.yaml" \
        --overwrite_output_dir \
        --report_to wandb \
        --run_name $RUN_NAME \
	--max_grad_norm 0.5 \
        --wandb-tags "$TASK_NAME"
}



if [ "$USE_SINGLE_TASK" = true ]; then
    echo "Single task finetuning"
    export OUTPUT_DIR=${prefix}"/ckpt/roberta/finetune/"$TASK_NAME"/lr_"$LR
    echo $MODEL_NAME
    echo "Finetuning on $TASK_NAME with LR=$LR and output_dir=$OUTPUT_DIR and model_name=$MODEL_NAME"


    if [ $TASK_NAME = "mnli" ]; then
        export BEST_METRIC="accuracy"
    elif [ $TASK_NAME = "mrpc" ]; then
        export BEST_METRIC="accuracy"
    elif [ $TASK_NAME = "sst2" ]; then
        export BEST_METRIC="accuracy"
    elif [ $TASK_NAME = "cola" ]; then
        export BEST_METRIC="matthews_correlation"
    elif [ $TASK_NAME = "stsb" ]; then
        export BEST_METRIC="spearmanr"
    elif [ $TASK_NAME = "rte" ]; then
        export BEST_METRIC="accuracy"
    elif [ $TASK_NAME = "qnli" ]; then
        export BEST_METRIC="accuracy"
    elif [ $TASK_NAME = "qqp" ]; then
        export BEST_METRIC="accuracy"
    fi

    finetune $TASK_NAME $MODEL_NAME
else
    echo "Multi-task finetuning"
    for LR in $LR_LIST
    do
        for TASK_NAME in $TASK_LIST
        do
            export OUTPUT_DIR=${prefix}/ckpt/roberta/finetune/$TASK_NAME/lr_$LR
            echo "Finetuning on $TASK_NAME with LR=$LR and output_dir=$OUTPUT_DIR and model_name=$MODEL_NAME"

            if [ $TASK_NAME = "mnli" ]; then
                export BEST_METRIC="accuracy"
            elif [ $TASK_NAME = "mrpc" ]; then
                export BEST_METRIC="accuracy"
            elif [ $TASK_NAME = "sst2" ]; then
                export BEST_METRIC="accuracy"
            elif [ $TASK_NAME = "cola" ]; then
                export BEST_METRIC="matthews_correlation"
            elif [ $TASK_NAME = "stsb" ]; then
                export BEST_METRIC="spearmanr"
            elif [ $TASK_NAME = "rte" ]; then
                export BEST_METRIC="accuracy"
            elif [ $TASK_NAME = "qnli" ]; then
                export BEST_METRIC="accuracy"
            elif [ $TASK_NAME = "qqp" ]; then
                export BEST_METRIC="accuracy"
            fi

            finetune $TASK_NAME $MODEL_NAME
            if [ $? -ne 0 ]; then
                echo "Finetuning failed for $TASK_NAME with LR=$LR"
                exit 1
            fi
        done
    done
fi
