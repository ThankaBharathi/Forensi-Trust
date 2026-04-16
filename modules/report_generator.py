import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors

def generate_user_report(user_id, profile_data, probability, verdict, filepath="report.pdf"):
    c = canvas.Canvas(filepath, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, height - 50, "ForensiTrust - Insider Threat Report")
    
    # User ID
    c.setFont("Helvetica", 14)
    c.drawString(50, height - 90, f"User ID: {user_id}")
    
    # Verdict
    color = colors.red if verdict == "INSIDER THREAT" else colors.green
    c.setFillColor(color)
    c.drawString(50, height - 120, f"Verdict: {verdict}")
    c.setFillColor(colors.black)
    
    # Probability
    c.drawString(50, height - 150, f"Threat Probability: {probability:.2%}")
    
    # Header for Profile Data
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 200, "Behavioral Profile Summary:")
    
    # Write stats
    c.setFont("Helvetica", 12)
    y_pos = height - 230
    
    for key, value in profile_data.items():
        if key not in ['user_id', 'label']:
            try:
                # If numeric, format nicely
                val_str = f"{float(value):.4f}"
            except:
                val_str = str(value)
            
            c.drawString(70, y_pos, f"{key}: {val_str}")
            y_pos -= 20
            
            if y_pos < 50:
                c.showPage()
                y_pos = height - 50
                c.setFont("Helvetica", 12)
                
    c.save()
    return filepath
