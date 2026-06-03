"""Module containing the DataFrame class, which provides a simple data structure."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator

from .utils.box import BL, BM, BR, ML, MM, MR, TL, TM, TR, H, V


def parse_column(
    data_raw: np.ndarray,
    column_name: str,
) -> tuple[list[str], np.ndarray]:
    """
    Parse a column from the raw data to float or dummified.

    Args:
        data_raw (np.ndarray): The raw data array from which to parse the column.
        column_name (str): The name of the column to parse.

    Returns:
        tuple: A tuple containing a list of column names
            and a numpy array of the parsed data.

    """
    try:
        data_float = np.array(data_raw).astype(float)
        column_names = [column_name]
    except ValueError:
        unique_values = np.unique(data_raw)

        data_float = np.zeros((len(data_raw), len(unique_values)), dtype=float)

        for i, val in enumerate(data_raw):
            data_float[i, np.where(unique_values == val)[0][0]] = 1
        column_names = [
            f"{column_name}${val.decode('utf-8') if isinstance(val, bytes) else val}"
            for val in unique_values
        ]

    return column_names, data_float


class DataFrame:
    """Class representing a simple DataFrame-like structure for tabular data."""

    __data: np.ndarray
    __columns: list[str]

    def __init__(self, data: np.ndarray, columns: list[str]) -> None:
        """
        Initialise the DataFrame with the provided data and column names.

        Args:
            data (np.ndarray): A 2D array containing the data for the DataFrame.
            columns (list[str]): A list of column names corresponding to the data.

        Raises:
            ValueError: If the input data is not a 2D array or if the number of
                columns in the data does not match the number of column names.

        """
        if data.ndim != 2:  # noqa: PLR2004
            err_txt = "Data must be a 2D array."
            raise ValueError(err_txt)
        if data.shape[1] != len(columns):
            err_txt = "Number of columns in data does not match number of column names."
            raise ValueError(err_txt)
        self.__data = data
        self.__columns = columns

    @staticmethod
    def read_csv(file_path: Path | str) -> DataFrame:
        """
        Read in a csv file to a DataFrame.

        Args:
            file_path (Path | str): The path to the csv file to read.

        Returns:
            DataFrame: A DataFrame containing the data from the csv file.

        """
        file_path = Path(file_path)
        data_raw = np.genfromtxt(file_path, dtype=object, delimiter=",")
        header = data_raw[0]
        header_str = [h.decode("utf-8") if isinstance(h, bytes) else h for h in header]
        data_raw = data_raw[1:]

        data = np.empty((data_raw.shape[0], 0), dtype=float)
        names = []

        for i, column in enumerate(data_raw.T):
            column_names, column_data = parse_column(column, header_str[i])
            data = np.column_stack((data, column_data))
            names += column_names

        return DataFrame(data, names)

    def copy(self) -> DataFrame:
        """
        Return a deep copy of the DataFrame.

        Returns:
            DataFrame: A new instance of DataFrame with copied data and columns.

        """
        return DataFrame(self.__data.copy(), self.__columns.copy())

    def nrows(self) -> int:
        """
        Return the number of rows in the DataFrame.

        Returns:
            int: The number of rows in the DataFrame.

        """
        return self.__data.shape[0]

    def head(self, n: int = 5) -> DataFrame:
        """
        Return the first n rows of the DataFrame.

        Args:
            n (int): The number of rows to return from the top of the DataFrame.

        Returns:
            DataFrame: A new DataFrame containing the first n rows
                of the original DataFrame.

        """
        return DataFrame(self.__data[:n], self.__columns)

    def split(self, proportion: float = 0.5) -> tuple[DataFrame, DataFrame]:
        """
        Split the DataFrame into two parts based on the specified proportion.

        Args:
            proportion (float): The proportion of the data to include in the 1st split.
                Must be between 0 and 1. Default is 0.5 (50%).

        Returns:
            tuple[DataFrame, DataFrame]: The two resulting DataFrames.

        """
        split_index = int(self.__data.shape[0] * proportion)
        return (
            DataFrame(self.__data[:split_index], self.__columns),
            DataFrame(self.__data[split_index:], self.__columns),
        )

    def shuffle(self) -> DataFrame:
        """
        Shuffle the rows of the DataFrame in place.

        Returns:
            DataFrame: The DataFrame instance with rows shuffled.

        """
        x = self.get_array().copy()
        rng = np.random.default_rng()
        rng.shuffle(x)
        return DataFrame(x, self.__columns)

    def get(self, column_name: str) -> np.ndarray:
        """
        Retrieve the data for a specific column by name.

        Args:
            column_name (str): The name of the column to retrieve.

        Returns:
            np.ndarray: The data for the specified column.

        Raises:
            ValueError: If the specified column name is not found in the DataFrame.

        """
        if column_name not in self.__columns:
            err_txt = f"Column '{column_name}' not found in DataFrame."
            raise ValueError(err_txt)
        col_index = self.__columns.index(column_name)
        return self.__data[:, col_index]

    def get_array(self) -> np.ndarray:
        """
        Return the underlying data array of the DataFrame.

        Returns:
            np.ndarray: The underlying data array.

        """
        return self.__data

    def iterate(self) -> Generator[dict[str, float]]:
        """
        Iterate over every row of the DataFrame.

        Yields:
            dict[str, float]: A dictionary mapping column names to values for each row.

        """
        for row in self.__data:
            yield {self.__columns[i]: row[i] for i in range(len(self.__columns))}

    def drop(self, column_name: str) -> DataFrame:
        """
        Return a new DataFrame with the specified column removed.

        Args:
            column_name (str): The name of the column to drop.

        Returns:
            DataFrame: A new DataFrame with the specified column removed.

        Raises:
            ValueError: If the specified column name is not found in the DataFrame.

        """
        if column_name not in self.__columns:
            err_txt = f"Column '{column_name}' not found in DataFrame."
            raise ValueError(err_txt)
        col_index = self.__columns.index(column_name)
        new_data = np.delete(self.__data, col_index, axis=1)
        new_columns = [col for col in self.__columns if col != column_name]
        self.__data = new_data
        self.__columns = new_columns
        return self

    def add(self, column_name: str, data: np.ndarray) -> DataFrame:
        """
        Return a new DataFrame with the specified column added.

        Args:
            column_name (str): The name of the column to add.
            data (np.ndarray): The data for the new column.

        Returns:
            DataFrame: A new DataFrame with the specified column added.

        Raises:
            ValueError:
                If the specified column name already exists in the DataFrame
                or if the length of the new column data does not match the
                number of rows in the DataFrame.

        """
        if column_name in self.__columns:
            err_txt = f"Column '{column_name}' already exists in DataFrame."
            raise ValueError(err_txt)
        if data.shape[0] != self.__data.shape[0]:
            err_txt = "Length of new column must match number of rows in DataFrame."
            raise ValueError(err_txt)
        self.__data = np.column_stack((self.__data, data))
        self.__columns.append(column_name)
        return self

    def names(self) -> list[str]:
        """
        Return the list of column names in the DataFrame.

        Returns:
            list[str]: The list of column names.

        """
        return self.__columns

    def rename(self, old_name: str, new_name: str) -> DataFrame:
        """
        Return a new DataFrame with the specified column renamed.

        Args:
            old_name (str): The current name of the column to rename.
            new_name (str): The new name for the column.

        Returns:
            DataFrame: A new DataFrame with the specified column renamed.

        """
        if old_name not in self.__columns:
            err_txt = f"Column '{old_name}' not found in DataFrame."
            raise ValueError(err_txt)
        if new_name in self.__columns:
            err_txt = f"Column '{new_name}' already exists in DataFrame."
            raise ValueError(err_txt)
        col_index = self.__columns.index(old_name)
        self.__columns[col_index] = new_name
        return self

    def to_string(self, rows: int = 10, formats: dict[str, str] | None = None) -> str:
        """
        Return a string representation of the DataFrame, formatted as a table.

        Args:
            rows (int): The number of rows to include in the string representation.
            formats (dict[str, str], optional): A dictionary mapping column names to
                format strings for formatting the values in those columns.
                If None, default formatting will be used for all columns.

        """
        arr_str: np.ndarray = np.empty(self.__data.shape, dtype=object)
        if formats is None:
            formats = {}

        for i, row in enumerate(self.__data[:rows]):
            for j, val in enumerate(row):
                ff = formats.get(self.__columns[j], ".2f")
                arr_str[i, j] = f"{val:{ff}}"

        arr_str = np.vstack((self.__columns, arr_str[:rows]))
        w = [max(len(col) for col in arr_str.T[i]) for i in range(arr_str.shape[1])]

        topbar = TL
        midbar = ML
        footerbar = ML
        bottombar = BL
        for ww in w:
            topbar += H * (ww + 2) + TM
            midbar += H * (ww + 2) + MM
            footerbar += H * (ww + 2) + BM
            bottombar += H * (ww + 2) + H

        topbar = topbar[:-1] + TR
        midbar = midbar[:-1] + MR
        footerbar = footerbar[:-1] + MR
        bottombar = bottombar[:-1] + BR

        out_ls = [topbar]
        for j, row in enumerate(arr_str):
            out_ls.append(
                f"{V} "
                + f" {V} ".join(f"{val:>{w[i]}}" for i, val in enumerate(row))
                + f" {V}",
            )
            if j == 0:
                out_ls.append(midbar)

        out_ls.append(footerbar)
        out_ls.append(
            f"{V} {self.nrows():>{sum(w) + 3 * (len(w) - 1) - 11},} rows total {V}",
        )
        out_ls.append(bottombar)
        return "\n".join(out_ls)

    def print(self, rows: int = 10, formats: dict[str, str] | None = None) -> None:
        """
        Print a string representation of the DataFrame, formatted as a table.

        Args:
            rows (int): The number of rows to include in the printed representation.
            formats (dict[str, str], optional): A dictionary mapping column names to
                format strings for formatting the values in those columns.
                If None, default formatting will be used for all columns.

        Returns:
            None

        """
        print(self.to_string(rows, formats))  # noqa: T201
