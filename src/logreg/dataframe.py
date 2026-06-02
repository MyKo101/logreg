from __future__ import annotations
import numpy as np


class DataFrame:
    __data: np.ndarray
    __columns: list[str]

    def __init__(self, data:np.ndarray,columns:list[str]):
        if data.ndim != 2:
            raise ValueError("Data must be a 2D array.")
        if data.shape[1] != len(columns):
            raise ValueError("Number of columns in data does not match number of column names.")
        self.__data = data
        self.__columns = columns

    def copy(self) -> DataFrame:
        return DataFrame(self.__data.copy(), self.__columns.copy())

    def nrows(self) -> int:
        return self.__data.shape[0]

    def head(self, n=5) -> DataFrame:
        return DataFrame(self.__data[:n], self.__columns)

    def get(self, column_name: str) -> np.ndarray:
        if column_name not in self.__columns:
            raise ValueError(f"Column '{column_name}' not found in DataFrame.")
        col_index = self.__columns.index(column_name)
        return self.__data[:, col_index]
    
    def get_array(self) -> np.ndarray:
        return self.__data
    
    def drop(self, column_name: str) -> DataFrame:
        if column_name not in self.__columns:
            raise ValueError(f"Column '{column_name}' not found in DataFrame.")
        col_index = self.__columns.index(column_name)
        new_data = np.delete(self.__data, col_index, axis=1)
        new_columns = [col for col in self.__columns if col != column_name]
        self.__data = new_data
        self.__columns = new_columns
        return self

    def add(self, column_name: str, data: np.ndarray) -> DataFrame:
        if column_name in self.__columns:
            raise ValueError(f"Column '{column_name}' already exists in DataFrame.")
        if data.shape[0] != self.__data.shape[0]:
            raise ValueError("Length of new column data must match number of rows in DataFrame.")
        self.__data = np.column_stack((self.__data, data))
        self.__columns.append(column_name)
        return self
    
    def names(self) -> list[str]:
        return self.__columns

    def rename(self, old_name: str, new_name: str) -> DataFrame:
        if old_name not in self.__columns:
            raise ValueError(f"Column '{old_name}' not found in DataFrame.")
        if new_name in self.__columns:
            raise ValueError(f"Column '{new_name}' already exists in DataFrame.")
        col_index = self.__columns.index(old_name)
        self.__columns[col_index] = new_name
        return self
    
    def to_string(self,rows:int=10,formats:dict[str,str]|None = None) -> str:
        out = ""
        arr_str:np.ndarray = np.empty(self.__data.shape, dtype=object)
        if formats is None:
            formats = {}


        for i,row in enumerate(self.__data[:rows]):
            for j,val in enumerate(row):
                ff = formats.get(self.__columns[j], '.2f')
                arr_str[i,j] = f"{val:{ff}}"

        arr_str = np.vstack((self.__columns, arr_str[:rows]))
        w = [max(len(col) for col in arr_str.T[i])  for i in range(arr_str.shape[1])]

        topbar = "\u250c"
        midbar = "\u251c"
        footerbar = "\u251c"
        bottombar = "\u2514"
        for ww in w:
            topbar += "\u2500" * (ww + 2) + "\u252c"
            midbar += "\u2500" * (ww + 2) + "\u253c"
            footerbar += "\u2500" * (ww + 2) + "\u2534"
            bottombar += "\u2500" * (ww + 2) + "\u2500"

        topbar = topbar[:-1] + "\u2510"
        midbar = midbar[:-1] + "\u2524"
        footerbar = footerbar[:-1] + "\u2524"
        bottombar = bottombar[:-1] + "\u2518"

        out += topbar + "\n"
        for j,row in enumerate(arr_str):
            out += "\u2502 "
            out += " \u2502 ".join(f"{val:>{w[i]}}" for i, val in enumerate(row)) + " \u2502\n"
            if j == 0:
                out += midbar + "\n"

        out += footerbar + "\n"
        out += f"\u2502 {self.nrows():>{sum(w) + 3*(len(w)-1)-11},} rows total \u2502\n"
        out += bottombar + "\n"
        return out

    def print(self,rows:int=10,formats:dict[str,str]|None = None) -> None:
        print(self.to_string(rows, formats))