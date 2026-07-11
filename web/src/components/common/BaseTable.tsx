import { Flex, Pagination, Table } from "antd";
import type { TableProps } from "antd";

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
  ...tableProps
}: BaseTableProps<T>) {
  const currentPage = paging ? Math.floor(paging.offset / paging.pageSize) + 1 : undefined;
  const estimatedTotal = paging
    ? paging.hasMore
      ? paging.offset + paging.pageSize + 1
      : paging.offset + paging.itemCount
    : undefined;

  return (
    <Flex vertical gap={8}>
      <Table<T>
        // Without an explicit `scroll.x`, AntD lets a wide table overflow its
        // container and the whole page (sidebar, header, Refresh button)
        // scrolls horizontally with it. `x: "max-content"` makes the Table's
        // own body the scroll container instead — everything outside it
        // stays put. `tableProps` spread after can still override per-view.
        scroll={{ x: "max-content" }}
        {...tableProps}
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
