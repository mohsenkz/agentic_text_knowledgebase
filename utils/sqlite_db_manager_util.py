from knowledge_base_agentic.tools.paper_class import PaperInfo
import openpyxl
import logging
import sqlite3
import xlrd
import sys


class SqliteManager:

    def create_paperinfo_table(sqlite_file_path):
        column_names = []
        for column_heading in column_headings:
            column_names.append(column_heading.value.lower().replace(" ", "_"))
        # Create sqlite table with fields of PaperInfo class
        sqlite_table_create_statement = "CREATE TABLE IF NOT EXISTS PaperInfo ("
        sqlite_table_create_statement += "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        for column_name in PaperInfo.__annotations__:
            sqlite_table_create_statement += column_name + " TEXT,"
        sqlite_table_create_statement = sqlite_table_create_statement[:-1] + ")"
        # Execute sqlite table create statement
        logging.info("Creating table PaperInfo in " + sqlite_file_path)

        conn = sqlite3.connect(sqlite_file_path)
        c = conn.cursor()
        c.execute(sqlite_table_create_statement)
        conn.commit()
        conn.close()
        logging.info("PaperInfo Table Created.")

    def insert_paperinfo(paper_info, sqlite_file_path):
        # Insert data into sqlite table
        logging.info("Inserting data into table PaperInfo in " + sqlite_file_path)
        sqlite_insert_statement = "INSERT INTO PaperInfo ("
        for column_name in column_names:
            sqlite_insert_statement += column_name + ","
        sqlite_insert_statement = sqlite_insert_statement[:-1] + ") VALUES ("
        for cell in row:
            sqlite_insert_statement += '"' + str(cell.value) + '",'
        sqlite_insert_statement = sqlite_insert_statement[:-1] + ")"
        conn = sqlite3.connect(sqlite_file_path)
        c = conn.cursor()
        c.execute(sqlite_insert_statement)
        conn.commit()
        # Close sqlite connection
        conn.close()
        logging.info("update_paperinfo Done")

    def update_paperinfo(paper_info, sqlite_file_path):
        # Update data into sqlite table
        logging.info("Inserting data into table PaperInfo in " + sqlite_file_path)
        sqlite_insert_statement = "INSERT INTO PaperInfo ("
        for column_name in column_names:
            sqlite_insert_statement += column_name + ","
        sqlite_insert_statement = sqlite_insert_statement[:-1] + ") VALUES ("
        for cell in row:
            sqlite_insert_statement += '"' + str(cell.value) + '",'
        sqlite_insert_statement = sqlite_insert_statement[:-1] + ")"
        conn = sqlite3.connect(sqlite_file_path)
        c = conn.cursor()
        c.execute(sqlite_insert_statement)
        conn.commit()
        # Close sqlite connection
        conn.close()
        logging.info("update_paperinfo Done")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            """Usage: python3 excel-to-sqlite.py <paper_info_json> <output_file> <module>
            Modules: xlrd, openpyxl"""
        )
        sys.exit(1)

    paper_info_json = sys.argv[1]
    output_filename = sys.argv[2]
    module = sys.argv[3]

    sqlite_manager = SqliteManager()
    sqlite_manager.create_paperinfo_table(output_filename)

    # TODO: deserialize paper_info
    paper_info = paper_info_json

    # Set logging level
    logging.basicConfig(level=logging.INFO)

    if module == "insert":
        sqlite_manager.insert_paperinfo(paper_info, output_filename)
    elif module == "update":
        sqlite_manager.update_paperinfo(paper_info, output_filename)
    else:
        print("Invalid module")
        sys.exit(1)
