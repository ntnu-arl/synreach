import json
from collections import defaultdict

class ObjectDatabase:
    def __init__(self, file_path):
        self.file_path = file_path
        self.by_name = {}
        self.by_category = defaultdict(list)
        self.by_source = defaultdict(list) # New: Track by origin
        self.load_data()

    def load_data(self):
        with open(self.file_path, "r") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                
                # --- NEW LOGIC ---
                # This sets preprocessed to False ONLY if it doesn't already exist
                obj.setdefault("preprocessed", False)
                
                # Indexing for fast lookups
                self.by_name[obj["name"]] = obj
                self.by_category[obj["category"]].append(obj)
                
                source = obj.get("source", "Unknown")
                self.by_source[source].append(obj)

    def get_by_category(self, category):
        """Returns a list of all non-ignored objects belonging to a specific category."""
        return [
            obj for obj in self.by_category.get(category, [])
            if not obj.get("Ignore", False)
        ]

    def get_all_sources(self):
        return list(self.by_source.keys())

    def get_by_name(self, name):
        """Returns an object by name if it is not ignored."""
        obj = self.by_name.get(name)
        if obj and not obj.get("Ignore", False):
            return obj
        return None
    
    def list_categories(self):
        return list(self.by_category.keys())

    def print_ignored(self):
        """Prints the names and categories of ignored objects."""
        ignored_objects = [
            (obj["name"], obj["category"])
            for obj in self.by_name.values()
            if obj.get("Ignore", False)
        ]

        print("Ignored Objects:")
        for name, category in ignored_objects:
            print(f"- Name: {name}, Category: {category}")
    
    def set_preprocessed_flag(self, name, preprocessed=True):
        """Sets the 'preprocessed' flag for a given object by name."""
        obj = self.by_name.get(name)
        if obj:
            obj["preprocessed"] = preprocessed
            # Optionally, save back to file or handle persistence here
            self.write_back()
    
    def write_back(self):
        """Writes the current state of the database back to the file."""
        with open(self.file_path, "w") as f:
            for obj in self.by_name.values():
                f.write(json.dumps(obj) + "\n")

if __name__ == "__main__":
    db = ObjectDatabase("objects/obj_lookup_table.jsonl")
    category_counts = {
        category: len(db.get_by_category(category))
        for category in db.list_categories()
    }
    print(f"Total Objects: {len(db.by_name)}")
    print(f"Categories: {category_counts} - ")
    print(f"Sources: {db.get_all_sources()}")
    print(f"Number of Ignored Objects: {len([obj for obj in db.by_name.values() if obj.get('Ignore', False)])}")
    print(f"Number of Preprocessed Objects: {len([obj for obj in db.by_name.values() if obj.get('preprocessed', False)])}")
    # print("Omniverse Objects:", db.get_from_source("Omniverse"))
    db.print_ignored()