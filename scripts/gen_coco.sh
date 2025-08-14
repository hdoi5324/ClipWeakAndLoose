#!/bin/bash

#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17631 > stdout17631.txt 2> stderr17631.txt
#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17630 > stdout17630.txt 2> stderr17630.txt

#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17648 > stdout17648.txt 2> stderr17648.txt
#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17647 > stdout17647.txt 2> stderr17647.txt

python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin_noclip.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17631 > stdout17631.txt 2> stderr17631.txt
python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin_noclip.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17630 > stdout17630.txt 2> stderr17630.txt

python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup_noclip.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17648 > stdout17648.txt 2> stderr17648.txt
python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup_noclip.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17647 > stdout17647.txt 2> stderr17647.txt
