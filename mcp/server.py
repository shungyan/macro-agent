from mcp.server.fastmcp import Context, FastMCP
import sys
from dotenv import load_dotenv
import os
import requests, json
from datetime import datetime
import ollama
import chromadb
from ollama import Client
import pandas as pd
from collections import defaultdict, Counter
import re
from dateutil.relativedelta import relativedelta
from collections import Counter
import fitz
from pathlib import Path
from openpyxl import Workbook
import uuid
import traceback


# Load .env file
load_dotenv()


mcp = FastMCP("service", host="0.0.0.0", port=3939)

# ==========================#
#  ____      _       ____  #
# |  _ \    / \     / ___| #
# | |_) |  / _ \   | |  _  #
# |  _ <  / ___ \  | |_| | #
# |_| \_\/_/   \_\  \____| #
# ==========================#


def read_text_file(file_path):
    """
    Reads a text file and returns its content as a string.
    Includes detailed error logging to debug why reading might fail.

    Args:
        file_path (str): Path to the text file.

    Returns:
        str: Content of the file, or empty string if error.
    """
    # If you are prepending /app/, keep it; otherwise comment this out for debugging
    # file_path = os.path.join("/app/", file_path)

    try:
        # Clean path
        file_path = file_path.replace("\\", "/").strip()
        abs_path = os.path.abspath(file_path)

        if not os.path.exists(abs_path):
            return "", {
                "requested_path": file_path,
                "absolute_path": abs_path,
                "exists": False,
            }

        with open(abs_path, "r", encoding="utf-8") as f:
            content = f.read()

        return content, {
            "requested_path": file_path,
            "absolute_path": abs_path,
            "exists": True,
            "size": len(content),
        }

    except Exception as e:
        return "", {
            "requested_path": file_path,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


@mcp.tool()
def read_manual(doc):
    content, info = read_text_file(doc)

    return {
        "manual content": content,
        "debug info": info,
    }

# @mcp.tool()
# def read_folder(folder_path: str) -> dict:
#     """
#     Returns all folders recursively.

#     Keys:
#         relative folder paths

#     Values:
#         full file paths inside that folder
#     """

#     folder = Path(folder_path)

#     if not folder.exists() or not folder.is_dir():
#         return {"error": f"Invalid folder path: {folder_path}"}

#     sections = {}

#     # include root folder itself
#     all_folders = [folder] + [f for f in folder.rglob("*") if f.is_dir()]

#     for current_folder in all_folders:

#         files = [
#             str(f.resolve())
#             for f in current_folder.iterdir()
#             if f.is_file()
#         ]

#         # relative path as key
#         relative_name = str(current_folder.relative_to(folder))

#         # make root cleaner
#         if relative_name == ".":
#             relative_name = folder.name

#         sections[relative_name] = files

#     return sections

@mcp.tool()
def read_folder(folder_path: str) -> dict:

    folder = Path(folder_path)

    # if not folder.exists() or not folder.is_dir():
    #     return {"error": f"Invalid folder path: {folder_path}"}

    folders = [
        f.name
        for f in folder.iterdir()
        if f.is_dir()
    ]

    files = [
        str(f.resolve())
        for f in folder.iterdir()
        if f.is_file()
    ]

    return {
        "folders": folders,
        "files": files
    }


@mcp.tool()
def get_seica_manual_categories():
    """
    get the list of seica manual folders available
    """
    folder_path = "./seica"

    return [
        f"/app/seica/{f}"
        for f in os.listdir(folder_path)
        if os.path.isdir(os.path.join(folder_path, f))
    ]


# @mcp.tool()
# def rag(query: str) -> dict:
#     """
#     use rag to get manual categories
#     Args:
#     query (str): Name of process which you want to know the process like how to turn on machine etc
#     """
#     client = Client(host="http://host.docker.internal:11434")
#     embedmodel = "qwen3-embedding:8b"
#     chroma = chromadb.HttpClient(host="host.docker.internal", port=7999)
#     collection = chroma.get_or_create_collection("seicamanual")
#     print(collection)
#     queryembed = client.embeddings(model=embedmodel, prompt=query)["embedding"]
#     print(queryembed)
#     relevantdocs = collection.query(query_embeddings=[queryembed], n_results=10)[
#         "documents"
#     ][0]

#     manuals = []

#     for doc in relevantdocs:
#         # content,info=read_text_file(doc)
#         manuals.append(
#             {
#                 "category": doc,
#                 # "manual_content": content,
#             }
#         )

#     return {"categories": manuals}


if __name__ == "__main__":
    try:
        # Run the server
        mcp.run(transport="streamable-http")

    except KeyboardInterrupt:
        print("Server shutting down gracefully...")
        print("Server has been shut down.")

    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)

    finally:
        print("Thank you for using MCP Server!")
