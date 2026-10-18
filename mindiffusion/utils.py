import json
from ast import literal_eval


class CfgNode:
    """ a lightweight configuration class, as in minGPT """

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return json.dumps(self.to_dict(), indent=4)

    def to_dict(self):
        return {k: v.to_dict() if isinstance(v, CfgNode) else v for k, v in self.__dict__.items()}

    def merge_from_args(self, args):
        """ update the config from strings like '--trainer.batch_size=32' or '--system.work_dir=/content/out' """
        for arg in args:
            key, val = arg.split('=', 1)
            *path, leaf = key.lstrip('-').split('.')
            obj = self
            for k in path:
                obj = getattr(obj, k)
            assert hasattr(obj, leaf), f"{key} is not an attribute of the config"
            try:
                val = literal_eval(val)  # numbers and tuples; anything else stays a string
            except (ValueError, SyntaxError):
                pass
            setattr(obj, leaf, val)
