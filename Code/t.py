from ansys.aedt.core import Hfss

hfss = Hfss(
    project=r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt",
    design="HFSSDesign2"
)

objects = hfss.modeler.object_names

for obj in objects:
    print(obj)


for name in hfss.modeler.object_names:

    obj = hfss.modeler[name]

    print("=" * 50)
    print("Name:", obj.name)
    print("Type:", obj.object_type)
    print("Material:", obj.material_name)
    print("Bounding box:", obj.bounding_box)

print(hfss.post.available_report_quantities())

# Print all excitation names in the design
print(hfss.design_excitations)

print(hfss.boundaries)
for b in hfss.boundaries:
    print(b.name, b.type)


hfss.release_desktop(close_desktop=True)


