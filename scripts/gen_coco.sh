#!/bin/bash

#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key 36df858d99988c63ee7ce81f67c88ccab21152bb1c3d5f4c5e551aa5 --host "https://squidle.org" --annotation_set_id 17631 > stdout17631.txt 2> stderr17631.txt
#python runbot.py models/hdoig/clip_point2bbox_bot/runbot_urchin.yaml --api_key 36df858d99988c63ee7ce81f67c88ccab21152bb1c3d5f4c5e551aa5 --host "https://squidle.org" --annotation_set_id 17630 > stdout17630.txt 2> stderr17630.txt

python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup_17648.yaml --api_key 36df858d99988c63ee7ce81f67c88ccab21152bb1c3d5f4c5e551aa5 --host "https://squidle.org" > stdout17648.txt 2> stderr17648.txt
python runbot.py models/hdoig/clip_point2bbox_bot/runbot_redcup_17647.yaml --api_key 36df858d99988c63ee7ce81f67c88ccab21152bb1c3d5f4c5e551aa5 --host "https://squidle.org" > stdout17647.txt 2> stderr17647.txt
