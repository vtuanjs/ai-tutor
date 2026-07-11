import { useCallback, useMemo, useRef, useState } from "react";
import { Flex, Pagination, Table } from "antd";
import type { TableProps } from "antd";
import type { ColumnType, ColumnsType } from "antd/es/table";

// A column with no explicit `width` still needs *some* share of the summed
// scroll width below — this is only a sizing fallback, not a rendered
// minimum, so it doesn't need to match any particular column's real content.
const FALLBACK_COLUMN_WIDTH = 150;

const MIN_COLUMN_WIDTH = 60;

// AntD's `fixed` table layout (required below so `ellipsis` truncates
// reliably — see the comment on `tableLayout`) only lays out correctly when
// `scroll.x` is a concrete pixel number; pairing it with the "max-content"
// keyword silently drops every column but one. Summing each column's own
// `width` gives exactly the number that makes the two agree, with no needed
// input from the caller.
function computeScrollX<T>(columns: ColumnsType<T> | undefined): number | undefined {
  if (!columns || columns.length === 0) return undefined;
  return columns.reduce((sum: number, col) => {
    const width = "width" in col ? col.width : undefined;
    return sum + (typeof width === "number" ? width : FALLBACK_COLUMN_WIDTH);
  }, 0);
}

// Stable per-column identity for the resize-width map — column objects are
// frequently re-created (inline literals) on every parent render, so we key
// off `key`/`dataIndex`/position rather than object identity.
function columnKey<T>(col: ColumnType<T>, index: number): string {
  if (col.key != null) return String(col.key);
  if ("dataIndex" in col && col.dataIndex != null) return String(col.dataIndex);
  return `col-${index}`;
}

interface ResizableTitleProps extends React.HTMLAttributes<HTMLTableCellElement> {
  width?: number;
  onResize?: (width: number) => void;
}

// Drag handle grafted onto the header `<th>` so any BaseTable column can be
// resized by dragging its right edge. AntD's Table has no built-in column
// resizing, and every column already carries a fixed pixel `width` (required
// for `tableLayout="fixed"`'s `ellipsis` truncation, see computeScrollX) —
// this just makes that width mutable from the header instead of only from
// props.
function ResizableTitle({ width, onResize, style, children, ...restProps }: ResizableTitleProps) {
  const thRef = useRef<HTMLTableCellElement>(null);
  const startXRef = useRef(0);
  const startWidthRef = useRef(0);
  const [resizing, setResizing] = useState(false);

  const handleMouseMove = useCallback(
    (e: MouseEvent) => {
      const delta = e.clientX - startXRef.current;
      onResize?.(Math.max(MIN_COLUMN_WIDTH, startWidthRef.current + delta));
    },
    [onResize],
  );

  const handleMouseUp = useCallback(() => {
    setResizing(false);
    document.removeEventListener("mousemove", handleMouseMove);
    document.removeEventListener("mouseup", handleMouseUp);
  }, [handleMouseMove]);

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      startXRef.current = e.clientX;
      startWidthRef.current = thRef.current?.offsetWidth ?? width ?? FALLBACK_COLUMN_WIDTH;
      setResizing(true);
      document.addEventListener("mousemove", handleMouseMove);
      document.addEventListener("mouseup", handleMouseUp);
    },
    [handleMouseMove, handleMouseUp, width],
  );

  if (width === undefined || !onResize) {
    return (
      <th style={style} {...restProps}>
        {children}
      </th>
    );
  }

  return (
    <th ref={thRef} style={{ ...style, position: "relative" }} {...restProps}>
      {children}
      <span
        onMouseDown={handleMouseDown}
        style={{
          position: "absolute",
          right: -4,
          top: 0,
          bottom: 0,
          width: 8,
          cursor: "col-resize",
          userSelect: "none",
          touchAction: "none",
          zIndex: 1,
          background: resizing ? "rgba(5, 145, 255, 0.3)" : undefined,
        }}
      />
    </th>
  );
}

// Cursor pagination for endpoints that only return `{items, has_more}` with
// no total count (every admin list endpoint in ai_tutor.api.admin). AntD's
// <Pagination> needs *some* total to render page numbers, so we feed it a
// lower-bound estimate that's always consistent with `hasMore`: exactly
// `offset + items.length` on the last page, or one page further than the
// current one otherwise — enough to keep Next enabled and the page count
// accurate as the user pages forward, without ever claiming a page exists
// past what the backend has confirmed.
export interface BaseTablePaging {
  offset: number;
  pageSize: number;
  hasMore: boolean;
  itemCount: number;
  onPageChange: (page: number) => void;
}

interface BaseTableProps<T extends object> extends Omit<TableProps<T>, "pagination"> {
  // Server-side cursor pagination: `dataSource` is just the current page.
  paging?: BaseTablePaging;
  // Client-side pagination: `dataSource` already holds the full list (e.g.
  // fully fetched then filtered/grouped in the browser), so AntD can compute
  // an exact total itself. Mutually exclusive with `paging`.
  pageSize?: number;
}

// Shared AntD Table wrapper for admin list views. Default (neither prop
// passed) renders a plain, unpaginated table. New list views should default
// to `paging` if the backend endpoint is offset/limit + has_more (mirror the
// _logic/use*.ts hooks already doing this — useEscalations/useSpans),
// or `pageSize` if the view fetches/derives its full dataset
// client-side (mirror useThreadSessions).
export default function BaseTable<T extends object>({
  paging,
  pageSize,
  loading,
  scroll,
  ...tableProps
}: BaseTableProps<T>) {
  const currentPage = paging ? Math.floor(paging.offset / paging.pageSize) + 1 : undefined;
  const estimatedTotal = paging
    ? paging.hasMore
      ? paging.offset + paging.pageSize + 1
      : paging.offset + paging.itemCount
    : undefined;

  // Per-column resized widths, keyed by columnKey — seeded lazily from each
  // column's own `width` (see ResizableTitle) rather than up front, so a
  // caller changing `columns` doesn't require resetting this state.
  const [widths, setWidths] = useState<Record<string, number>>({});

  const resizableColumns = useMemo<ColumnsType<T> | undefined>(() => {
    return tableProps.columns?.map((col, index) => {
      const key = columnKey(col as ColumnType<T>, index);
      const width = widths[key] ?? (typeof col.width === "number" ? col.width : FALLBACK_COLUMN_WIDTH);
      return {
        ...col,
        width,
        onHeaderCell: () => ({
          width,
          onResize: (newWidth: number) => setWidths((prev) => ({ ...prev, [key]: newWidth })),
        }),
      } as ColumnType<T>;
    });
  }, [tableProps.columns, widths]);

  return (
    <Flex vertical gap={8}>
      <Table<T>
        {...tableProps}
        columns={resizableColumns}
        components={{
          header: { cell: ResizableTitle },
        }}
        // Without an explicit `scroll.x`, AntD lets a wide table overflow its
        // container and the whole page (sidebar, header, Refresh button)
        // scrolls horizontally with it — summing the columns' own widths
        // makes the Table's own body the scroll container instead, so
        // everything outside it stays put. A caller-supplied `scroll` wins.
        scroll={scroll ?? { x: computeScrollX(resizableColumns) }}
        // AntD's default `table-layout: auto` sizes each column to fit its
        // content BEFORE `ellipsis`'s CSS truncation applies — an unbreakable
        // long string (base64, a URL, a token) just widens the column instead
        // of being clipped, so a column's `width` was only ever a hint. Fixed
        // layout makes `width` authoritative, so `ellipsis` columns actually
        // truncate regardless of content shape. (Needs a numeric `scroll.x`,
        // not "max-content", to lay out correctly — see computeScrollX.)
        tableLayout="fixed"
        loading={loading}
        pagination={
          paging
            ? false
            : pageSize
              ? {
                  pageSize,
                  showSizeChanger: false,
                  showTotal: (total, range) => `${range[0]}-${range[1]} of ${total}`,
                }
              : false
        }
      />
      {paging && (
        <Flex justify="flex-end">
          <Pagination
            size="small"
            disabled={!!loading}
            current={currentPage}
            pageSize={paging.pageSize}
            total={estimatedTotal}
            showSizeChanger={false}
            showTotal={(_, range) =>
              paging.hasMore
                ? `${range[0]}-${range[1]} of many`
                : `${range[0]}-${range[1]} of ${estimatedTotal}`
            }
            onChange={(page) => paging.onPageChange(page)}
          />
        </Flex>
      )}
    </Flex>
  );
}
