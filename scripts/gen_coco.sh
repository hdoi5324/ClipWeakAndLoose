#!/bin/bash

api_token=""
echo ${api_token}

# 

# VARIABLE ABLATION
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.dummy_size=64 bot_parameters.starting_page=20 > stdout_17714_b64.txt 2> stderr_17714_b64.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.starting_page=5 bot_parameters.dummy_size=128 > stdout_17714_b128.txt 2> stderr_17714_b128.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.6 > stdout_17714_t06.txt 2> stderr_17714_t06.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17714.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.5 > stdout_17714_t05.txt 2> stderr_17714_t05.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.prob_thresh=0.6 > stdout_17711_t06.txt 2> stderr_17711_t06.txt


python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17631.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17631.txt 2> stderr17631.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_urchin_17630.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17630.txt 2> stderr17630.txt

python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17648.yaml --api_key ${api_token} --host "https://squidle.org" > stdout17648.txt 2> stderr17648.txt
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
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]" > stdout_noclip_17711.txt 2> stderr_noclip_17711.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org"  bot_parameters.use_sam=False  > stdout_nosam_17711.txt 2> stderr_nosam_17711.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_redcup_17711.yaml --api_key ${api_token} --host "https://squidle.org" bot_parameters.pos_prompts="[]"  bot_parameters.use_sam=False > stdout_noclip_nosam_17711.txt 2> stderr_noclip_nosam_17711.txt

#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_ob_17863.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_17863.txt 2> stderr_17863.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_ob_noclip_nosam_17863.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_noclip_nosam_17863.txt 2> stderr_noclip_nosam_17863.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_ob_noclip_17863.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_noclip_17863.txt 2> stderr_noclip_17863.txt
#python runbot.py --cfg models/hdoig/clip_point2bbox_bot/runbot_ob_nosam_17863.yaml --api_key ${api_token} --host "https://squidle.org" > stdout_nosam_17863.txt 2> stderr_nosam_17863.txt
