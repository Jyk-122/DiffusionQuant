export CUDA_VISIBLE_DEVICES=4

# for config in configs/conv2d_per_*.yaml; do
#     name=$(basename "$config" .yaml)
#     python example.py \
#         --prompt "一只坐在窗台上的橘猫" \
#         --num-inference-steps 8 \
#         --resolution 1024 \
#         --quant-config $config \
#         --output "dit_text_$name.png"
# done

python example.py \
    --prompt "一只坐在窗台上的橘猫" \
    --num-inference-steps 8 \
    --resolution 1024 \
    --quant-config ./configs/conv2d_per_group_flatten_channel.yaml \
    --output "dit_text_$name.png"
 
