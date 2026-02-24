import argparse
import yaml
import ast

from collections.abc import MutableMapping

import importlib
from sqapi.request import query_filter as qf
import os


def create_parser():
    parser = argparse.ArgumentParser(description="A script for running bots on specific models using the runbot.yaml setup")

    # Add some additional custom cli args not related to the model
    parser.add_argument('--cfg', help="Path to a runbot.yaml config file which contains all the parameters required to run a model", type=str)
    parser.add_argument('--annotation_set_id', help="Process specific annotation_set", type=int)
    parser.add_argument('--user_group_id', help="Process all annotation_sets contained in a specific user_group", type=int)
    parser.add_argument('--affiliation_group_id', help="Process all annotation_sets contained in a specific Affiliation (NOTE: this may yeild unexpected results due to dataset privacy restrictions)",type=int)
    parser.add_argument('--after_date', help="Process all annotation_sets after a date YYYY-MM-DD", type=str)
    parser.add_argument('--media_count_max', help="Process annotation_sets that have less than a specific number of media objects", type=int)
    parser.add_argument('--api_key', required=True, default=None, help="the API key for the user on that `host`. If omitted (recommended), you'll be prompted to log in.", type=str)
    parser.add_argument('--host', default=None, help="SQ+ host", type=str)

    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


class ConfigDict(MutableMapping):
    def __init__(self, initial_data=None):
        self._data = dict(initial_data) if initial_data else {}

    @classmethod
    def from_yaml(cls, filepath):
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls(data)

    def merge(self, other_config):
        if isinstance(other_config, ConfigDict):
            other_data = other_config._data
        elif isinstance(other_config, dict):
            other_data = other_config
        else:
            raise TypeError("Can only merge with ConfigDict or dict")

        self._data = self._recursive_merge(self._data, other_data)

    def _recursive_merge(self, base, update):
        for key, value in update.items():
            if (
                key in base and isinstance(base[key], dict)
                and isinstance(value, dict)
            ):
                base[key] = self._recursive_merge(base[key], value)
            else:
                base[key] = value
        return base
    

    def merge_from_args(self, args_list):
        for arg in args_list:
            if '=' not in arg:
                raise ValueError(f"Invalid argument format: {arg}")
            key_path, value = arg.split('=', 1)
            keys = key_path.split('.')
            value = self._parse_value(value)
            self._set_nested_value(keys, value)
    
    def _set_nested_value(self, keys, value):
        d = self._data
        for key in keys[:-1]:
            if key not in d or not isinstance(d[key], dict):
                d[key] = {}
            d = d[key]
        d[keys[-1]] = value
    
    def _parse_value(self, value):
        try:
            # Safely evaluate Python literals (int, float, list, bool, None, etc.)
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # Fallback to string if parsing fails
            return value

    # Implementing MutableMapping methods
    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        return f"ConfigDict({self._data})"


def get_cfg(cfg_file):
    # Load YAML data from a file into a Python dictionary
    return ConfigDict.from_yaml(cfg_file)


def get_bot(cfg, modle_path, **kw):
    # Build up bot params
    bot_kw = cfg.get("bot_parameters", {})
    bot_kw.update(kw)
    annotator_info = dict(
        name=cfg.get("name"),
        description=cfg.get("description"),
        is_full_bio_score=cfg.get("properties", {}).get("is_full_bio_score", False),
        is_real_science=cfg.get("properties", {}).get("is_real_science", False))
    metadata = dict(
        model=cfg.get("model_file"),
        bot=cfg.get('bot'),
        **cfg.get("metadata", {}))
    bot_kw['metadata'] = metadata
    bot_kw['annotator_info'] = annotator_info

    # Resolve model_path
    if cfg.get("model_file") is not None:
        bot_kw['model_path'] = os.path.join(modle_path, cfg.get("model_file"))
        if not os.path.isfile(bot_kw['model_path']):
            os.system(f"aws s3 cp {cfg['model_url']} {bot_kw['model_path']}")

    # Resolve label_map_file
    if cfg.get("label_map_file") is not None:
        bot_kw['label_map_file'] = os.path.join(modle_path, cfg.get("label_map_file"))

    # Split the class path into module and class name
    module_name, class_name = cfg.get('bot').rsplit('.', 1)

    # Dynamically get the class from the module
    BotClass = getattr(importlib.import_module(module_name), class_name)

    # instantiate bot
    # print(bot_kw)
    return BotClass(**bot_kw)


def get_annotation_set_query(sqapi, params):
    has_sufficient_filter = False

    # Initialise annotation_set request using sqapi instance in Annotator class
    r = sqapi.get("/api/annotation_set")

    # Filter annotation sets based on ID
    if params.get("annotation_set_id"):
        r.filter("id", "eq", params.get("annotation_set_id"))
        has_sufficient_filter = True
    else:
        # Only return annotation_sets that do not already have suggestions from this user
        r.filter_not(qf("children", "any", val=qf("user_id", "eq", sqapi.current_user.get("id"))))

    # Constrain date ranges to annotation_sets ceated after a specific date
    if params.get("after_date"):
        r.filter("created_at", "gt", params.get("after_date"))

    # Filter annotation_sets based on a user group
    if params.get("user_group_id"):
        r.filter("usergroups", "any", val=qf("id", "eq", params.get("user_group_id")))
        has_sufficient_filter = True

    if params.get("affiliation_group_id"):
        r.filter("user", "has", val=qf("affiliations_usergroups", "any", val=qf("group_id", "eq", params.get("affiliation_group_id"))))
        has_sufficient_filter = True

    if params.get("media_count_max"):
        r.filter("media_count", "lte", params.get("media_count_max"))

    assert has_sufficient_filter, \
        "The annotation_set filter is not sufficiently constrained. " \
        "Please check your input arguments and set some criteria."

    return r


def run_bot_model(botcfg_file, args, annotation_set_params, host=None, api_key=None, poll=False, **kw):
    cfg = get_cfg(botcfg_file)
    cfg.merge_from_args(args.opts)
    
    bot = get_bot(cfg, os.path.dirname(botcfg_file), host=host, api_key=api_key, **kw)
    annotation_set_parameters = cfg.get('annotation_set_parameters', {})
    annotation_set_parameters.update(annotation_set_params)
    r = get_annotation_set_query(bot.sqapi, annotation_set_parameters)
    if poll:
        bot.start(r)   # start process loop with poll_delay param
    else:
        bot.run(r)      # only run once
    # time.sleep(random.randint(30, 60))


if __name__ == '__main__':
    parser = create_parser()
    args, unknown = parser.parse_known_args()
    # cfg = get_cfg(args.cfg)

    # Configure bot params from cfg file and override with CLI args if provided
    annotation_set_parameters = {k: v for k, v in vars(args).items() if v is not None}

    run_bot_model(args.cfg, args, annotation_set_parameters, host=args.host, api_key=args.api_key, poll=True)
