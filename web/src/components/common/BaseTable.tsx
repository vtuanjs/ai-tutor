import { Button, Flex, Table } from "antd";
import type { TableProps } from "antd";

// Offset/limit paging controls, matching the backend's `{items, has_more}`
// list contract (ai_tutor.api.admin.*) — there's no total count to drive
// AntD's numbered pagination, so Previous/Next against `has_more` is the
// only shape the API supports.
export interface BaseTablePaging {
  offset: number;
  hasMore: boolean;
  onPrev: () => void;
  onNext: () => void;
}

interface BaseTableProps<T extends object> extends Omit<TableProps<T>, "pagination"> {
  // Server-side cursor pagination: `dataSource` is just the current page and
  // the total count is unknown, so page through `has_more` with Previous/Next
  // (the shape every `{items, has_more}` admin list endpoint supports).
  paging?: BaseTablePaging;
  // Client-side pagination: `dataSource` already holds the full list (e.g.
  // fully fetched then grouped/filtered in the browser) and AntD's own
  // numbered pagination can page through it directly. Mutually exclusive
  // with `paging` — pass at most one.
  pageSize?: number;
}

// Shared AntD Table wrapper for admin list views. Default (neither prop
// passed) renders a plain, unpaginated table. New list views should default
// to `paging` if the backend endpoint is offset/limit + has_more (mirror the
// _logic/use*.ts hooks already doing this — useEscalations/useSpans/
// useEvalRuns), or `pageSize` if the view fetches/derives its full dataset
// client-side (mirror useThreadSessions).
export default function BaseTable<T extends object>({
  paging,
  pageSize,
  loading,
  ...tableProps
}: BaseTableProps<T>) {
  return (
    <Flex vertical gap={8}>
      <Table<T>
        {...tableProps}
        loading={loading}
        pagination={
          paging ? false : pageSize ? { pageSize, showSizeChanger: false } : false
        }
      />
      {paging && (
        <Flex gap={8} justify="flex-end">
          <Button disabled={paging.offset === 0 || !!loading} onClick={paging.onPrev}>
            Previous
          </Button>
          <Button disabled={!paging.hasMore || !!loading} onClick={paging.onNext}>
            Next
          </Button>
        </Flex>
      )}
    </Flex>
  );
}
