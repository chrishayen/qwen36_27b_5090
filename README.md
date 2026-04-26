using run-local for up to 180 t/s
run-nvfp was working fine but I prefered local. might still work.
run.sh is more conservative I think. It was the first iteration.

kimi constructed from various reddit posts

https://www.reddit.com/r/LocalLLaMA/comments/1sv8eua/qwen3627b_at_80_tps_with_218k_context_window_on/
https://medium.com/@fzbcwvv/an-overnight-stack-for-qwen3-6-27b-85-tps-125k-context-vision-on-one-rtx-3090-0d95c6291914
https://www.reddit.com/r/LocalLLaMA/comments/1steip4/qwen_36_27b_is_a_beast/

dflash was never working.

If there's a way to optimize this further please PR. It's good enough for what I'm doing, except for the smaller context and the qwen parser failing more than I'd like. 
