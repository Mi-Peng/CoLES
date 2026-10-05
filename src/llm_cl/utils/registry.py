
class Registry(object):
    def __init__(self, name):
        """
        Args:
            name (str): the name of this registry
        """
        self._name = name

        self._obj_map = {}

    def register(self, name: str | None = None):
        def decorator(cls_or_func):
            obj_name = name or cls_or_func.__name__
            if obj_name in self._obj_map:
                raise KeyError(f"Obj {obj_name} has already exists in {self._name}.")
            self._obj_map[obj_name] = cls_or_func
            return cls_or_func
        return decorator

    def get(self, name):
        obj = self._obj_map.get(name)
        if obj is None:
            raise KeyError("No object named '{}' in '{}' registry".format(name, self._name))
        return obj
    
    @property
    def keys(self):
        return list(self._obj_map.keys())