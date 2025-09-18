#!/usr/bin/env python3
"""
Medical Form OCR Extractor - GUI Application
A user-friendly Windows application for extracting data from medical forms
"""

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import json
import threading
import os
import cv2
from PIL import Image, ImageTk
import subprocess
import sys

class MedicalFormExtractorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Medical Form OCR Extractor")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)

        # Set window icon (optional)
        try:
            self.root.iconbitmap(default='')  # You can add an icon file later
        except:
            pass

        # Initialize variables
        self.selected_image_path = None
        self.extracted_data = None
        self.processing = False

        # Create the main UI
        self.create_widgets()

        # Center the window
        self.center_window()

    def center_window(self):
        """Center the window on the screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')

    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        main_frame.rowconfigure(3, weight=1)

        # Title
        title_label = ttk.Label(main_frame, text="Medical Form OCR Extractor",
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))

        # Image selection section
        image_frame = ttk.LabelFrame(main_frame, text="Step 1: Select Medical Form Image", padding="10")
        image_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        image_frame.columnconfigure(1, weight=1)

        ttk.Label(image_frame, text="Selected Image:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))

        self.image_path_var = tk.StringVar(value="No image selected")
        image_path_label = ttk.Label(image_frame, textvariable=self.image_path_var,
                                   foreground="blue", wraplength=400)
        image_path_label.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))

        browse_button = ttk.Button(image_frame, text="Browse...", command=self.browse_image)
        browse_button.grid(row=0, column=2)

        # Processing section
        process_frame = ttk.LabelFrame(main_frame, text="Step 2: Process Image", padding="10")
        process_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))

        self.process_button = ttk.Button(process_frame, text="Extract Data from Image",
                                       command=self.process_image, state=tk.DISABLED)
        self.process_button.grid(row=0, column=0)

        self.progress_var = tk.StringVar(value="")
        progress_label = ttk.Label(process_frame, textvariable=self.progress_var,
                                 foreground="green")
        progress_label.grid(row=0, column=1, padx=(20, 0))

        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Step 3: Extracted Data (JSON Format)", padding="10")
        results_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)

        # Create scrolled text for JSON display
        self.json_text = scrolledtext.ScrolledText(results_frame, wrap=tk.WORD,
                                                 font=("Consolas", 10))
        self.json_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Save button
        self.save_button = ttk.Button(results_frame, text="Save JSON to File",
                                    command=self.save_json, state=tk.DISABLED)
        self.save_button.grid(row=1, column=0, pady=(10, 0))

        # Status bar
        self.status_var = tk.StringVar(value="Ready to process medical forms")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var,
                             relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))

    def browse_image(self):
        """Open file dialog to select an image"""
        filetypes = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("All files", "*.*")
        ]

        filename = filedialog.askopenfilename(
            title="Select Medical Form Image",
            filetypes=filetypes
        )

        if filename:
            self.selected_image_path = filename
            self.image_path_var.set(os.path.basename(filename))
            self.process_button.config(state=tk.NORMAL)
            self.status_var.set(f"Image selected: {os.path.basename(filename)}")
            self.json_text.delete(1.0, tk.END)
            self.save_button.config(state=tk.DISABLED)

    def process_image(self):
        """Process the selected image in a separate thread"""
        if not self.selected_image_path:
            messagebox.showerror("Error", "Please select an image first!")
            return

        if self.processing:
            return

        self.processing = True
        self.process_button.config(state=tk.DISABLED, text="Processing...")
        self.progress_var.set("Processing image...")
        self.status_var.set("Extracting data from medical form...")

        # Start processing in a separate thread
        thread = threading.Thread(target=self.process_image_thread)
        thread.daemon = True
        thread.start()

    def process_image_thread(self):
        """Process the image in a separate thread"""
        try:
            # Import the OCR extraction functionality
            from simple_ocr_extraction import process_medical_form

            # Check if model file exists
            model_path = 'best.pt'
            if not os.path.exists(model_path):
                self.root.after(0, lambda: self.show_error(
                    "Model file not found!",
                    f"The required model file was not found at: {model_path}\n\n"
                ))
                return

            # Process the image
            self.progress_var.set("Running OCR extraction...")
            result = process_medical_form(self.selected_image_path, model_path, conf_threshold=0.5)

            if result is None:
                self.root.after(0, lambda: self.show_error(
                    "Processing Failed",
                    "Failed to process the medical form image.\n\n"
                    "Please check that the image is valid and try again."
                ))
                return

            self.extracted_data = result

            # Update the UI with results
            self.root.after(0, self.display_results)

        except ImportError as e:
            self.root.after(0, lambda: self.show_error(
                "Missing Dependencies",
                f"Required libraries are not installed: {str(e)}\n\n"
                "Please install the required dependencies."
            ))
        except Exception as e:
            self.root.after(0, lambda: self.show_error(
                "Processing Error",
                f"An error occurred while processing the image: {str(e)}"
            ))
        finally:
            self.root.after(0, lambda: self.reset_processing_state())

    def display_results(self):
        """Display the extracted JSON data in the text widget"""
        try:
            # Format JSON with indentation
            formatted_json = json.dumps(self.extracted_data, indent=2, ensure_ascii=False)

            # Clear and insert the JSON
            self.json_text.delete(1.0, tk.END)
            self.json_text.insert(tk.END, formatted_json)

            # Enable save button
            self.save_button.config(state=tk.NORMAL)

            # Update status
            fields_detected = self.extracted_data.get('_metadata', {}).get('fields_detected', 0)
            total_fields = self.extracted_data.get('_metadata', {}).get('total_fields', 19)
            self.status_var.set(f"Successfully extracted data! Fields detected: {fields_detected}/{total_fields}")
            self.progress_var.set("✓ Processing complete!")

        except Exception as e:
            self.show_error("Display Error", f"Error displaying results: {str(e)}")

    def save_json(self):
        """Save the extracted JSON data to a file"""
        if not self.extracted_data:
            messagebox.showwarning("No Data", "No data to save. Please process an image first.")
            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Save Extracted Data"
        )

        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.extracted_data, f, indent=2, ensure_ascii=False)

                messagebox.showinfo("Success", f"Data saved successfully to:\n{filename}")
                self.status_var.set(f"Data saved to: {os.path.basename(filename)}")

            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save file: {str(e)}")

    def show_error(self, title, message):
        """Show error message dialog"""
        messagebox.showerror(title, message)

    def reset_processing_state(self):
        """Reset the processing state after completion or error"""
        self.processing = False
        self.process_button.config(state=tk.NORMAL, text="Extract Data from Image")
        if not self.progress_var.get().startswith("✓"):
            self.progress_var.set("")

def main():
    """Main function to run the GUI application"""
    try:
        # Check if required libraries are available
        import cv2
        
        from PIL import Image
        import pytesseract
    except ImportError as e:
        root = tk.Tk()
        root.withdraw()  # Hide the main window
        messagebox.showerror(
            "Missing Dependencies",
            f"Required libraries are not installed: {str(e)}\n\n"
            "Please install the required packages:\n"
            "pip install opencv-python ultralytics pillow pytesseract\n\n"
            "Also ensure Tesseract OCR is installed on your system."
        )
        root.destroy()
        return

    # Check if Tesseract is available
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Tesseract Not Found",
            "Tesseract OCR is not installed or not in PATH.\n\n"
            "Please install Tesseract OCR from:\n"
            "https://github.com/UB-Mannheim/tesseract/wiki\n\n"
            "And make sure it's added to your system PATH."
        )
        root.destroy()
        return

    # Create and run the GUI
    root = tk.Tk()
    app = MedicalFormExtractorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
