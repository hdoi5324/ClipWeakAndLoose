#!/bin/bash

python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17630
python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17631

python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17647
python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup.yaml --api_key xxx --host "https://squidle.org" --annotation_set_id 17648
