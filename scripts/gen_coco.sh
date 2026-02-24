#!/bin/bash

api_token="55b8a63bdd5ab8244fc03fb201745a3a8f708f692bda5ed6075588e7"
echo ${api_token}
export HF_TOKEN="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"
# 

# VARIABLE ABLATION
# dummy_size
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.dummy_size=64 > stdout_17714_b64.txt 2> stderr_17714_b64.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.dummy_size=128 > stdout_17714_b128.txt 2> stderr_17714_b128.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.dummy_size=64 > stdout_17711_b64.txt 2> stderr_17711_b64.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.dummy_size=128 > stdout_17711_b128.txt 2> stderr_17711_b128.txt

#anchor_sizes
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.anchor_sizes=[64] bot_parameters.strides=[32] > stdout_17714_a64.txt 2> stderr_17714_a64.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.anchor_sizes=[64] bot_parameters.strides=[32] > stdout_17711_a64.txt 2> stderr_17711_a64.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.anchor_sizes=[128] bot_parameters.strides=[64] > stdout_17714_a128.txt 2> stderr_17714_a128.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.anchor_sizes=[128] bot_parameters.strides=[64] > stdout_17711_a128.txt 2> stderr_17711_a128.txt

#prob_thresh
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.6 > stdout_17714_t06.txt 2> stderr_17714_t06.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.6 > stdout_17711_t06.txt 2> stderr_17711_t06.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.8 > stdout_17714_t08.txt 2> stderr_17714_t08.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.8 > stdout_17711_t08.txt 2> stderr_17711_t08.txt

## Getting annotations - no ablation
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17631.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17631.txt 2> stderr17631.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17630.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17630.txt 2> stderr17630.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17648.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17648.txt 2> stderr17648.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17647.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17647.txt 2> stderr17647.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_noclip_17631.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17631.txt 2> stderr17631.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_noclip_17630.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17630.txt 2> stderr17630.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_noclip_17648.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17648.txt 2> stderr17648.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_noclip_17647.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17647.txt 2> stderr17647.txt

# CLIP/SAM ablations
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_17714.txt 2> stderr_17714.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_sam=False > stdout_noclip_nosam_17714.txt 2> stderr_noclip_nosam_17714.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" > stdout_noclip_17714.txt 2> stderr_noclip_17714.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_sam=False > stdout_nosam_17714.txt 2> stderr_nosam_17714.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_17711.txt 2> stderr_17711.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]"  bot_parameters.use_sam=False > stdout_noclip_nosam_17711.txt 2> stderr_noclip_nosam_17711.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" > stdout_noclip_17711.txt 2> stderr_noclip_17711.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_sam=False  > stdout_nosam_17711.txt 2> stderr_nosam_17711.txt


#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_anemone_18051.txt 2> stderr_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" > stdout_noclip_anemone_18051.txt 2> stderr_noclip_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]"  bot_parameters.use_sam=False > stdout_noclip_nosam_anemone_18051.txt 2> stderr_noclip_nosam_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_sam=False  > stdout_nosam_anemone_18051.txt 2> stderr_nosam_anemone_18051.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=10 > stdout_noclipbg10_anemone_18051.txt 2> stderr_noclipbg10_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=5 > stdout_noclipbg5_anemone_18051.txt 2> stderr_noclipbg5_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=4 > stdout_noclipbg4_anemone_18051.txt 2> stderr_noclipbg4_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=3 > stdout_noclipbg3_anemone_18051.txt 2> stderr_noclipbg3_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=2 > stdout_noclipbg2_anemone_18051.txt 2> stderr_noclipbg2_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=1 > stdout_noclipbg1_anemone_18051.txt 2> stderr_noclipbg1_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=5 > stdout_bg5_anemone_18051.txt 2> stderr_bg5_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=4 > stdout_bg4_anemone_18051.txt 2> stderr_bg4_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=3 > stdout_bg3_anemone_18051.txt 2> stderr_bg3_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=2 > stdout_bg2_anemone_18051.txt 2> stderr_bg2_anemone_18051.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=1 > stdout_bg1_anemone_18051.txt 2> stderr_bg1_anemone_18051.txt



for num_bg in 7 8 6 9
do
  python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=${num_bg} > stdout_noclipbg${num_bg}_anemone_18051.txt 2> stderr_noclipbg${num_bg}_anemone_18051.txt
  python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=${num_bg} > stdout_bg${num_bg}_anemone_18051.txt 2> stderr_bg${num_bg}_anemone_18051.txt
done

#for num_bg in 1 2 3 4 5 10 20 50 100
#do
  #python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.use_background=${num_bg} > stdout_bg${num_bg}_anemone_18051.txt 2> stderr_bg${num_bg}_anemone_18051.txt
  #python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_anemone_18051.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" bot_parameters.use_background=${num_bg} > stdout_noclipbg${num_bg}_anemone_18051.txt 2> stderr_noclipbg${num_bg}_anemone_18051.txt
#done

