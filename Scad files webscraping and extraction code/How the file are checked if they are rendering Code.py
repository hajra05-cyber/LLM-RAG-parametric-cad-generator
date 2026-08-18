import os
import subprocess
import csv


folder_path = r"Data\2260 folder with comment added"
output_folder = os.path.join(folder_path, "rendering for 2.2k commented")
os.makedirs(output_folder, exist_ok=True)

openscad_path = r"C:\Program Files\OpenSCAD\openscad.com" # Access OpenSCAD via subprocess 
results = []


# Open each file 
for filename in os.listdir(folder_path):
    if filename.endswith(".scad"):
        file_path = os.path.join(folder_path, filename)
        output_png = os.path.join(output_folder, filename.replace(".scad", ".png"))


# skip a file if its pnj already exists in the output folder
        if os.path.exists(output_png):
            status = "Skipped (file has been rendered already)"
        else:
            try:
                result = subprocess.run(
                    [openscad_path, "-o", output_png, file_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    
                # set timeout so that render should be done in 10 seconds 
                    timeout=10  
                )

                if result.returncode == 0:
                    status = "OK"
                else:
                    status = f"Error: {result.stderr.strip()[:150]}"

            except Exception as e:
                status = f"Exception: {str(e)}"

        results.append([filename, status])

#
csv_path = os.path.join(folder_path, "openscad_validation_results.csv")  #Write a result log to a CSV file 
with open(csv_path, "w", newline='', encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["File", "Status"])
    writer.writerows(results)

print(f"Done! See validation results at: {csv_path}")
