
from pptx import Presentation
import os

ppt_path = "Mid Review PPT Template.pptx"

if not os.path.exists(ppt_path):
    print(f"Error: {ppt_path} not found.")
else:
    try:
        prs = Presentation(ppt_path)
        print(f"Total Slides: {len(prs.slides)}")
        for i, slide in enumerate(prs.slides):
            title = "No Title"
            if slide.shapes.title:
                title = slide.shapes.title.text
            print(f"Slide {i+1}: {title}")
    except Exception as e:
        print(f"Error reading PPTX: {e}")
