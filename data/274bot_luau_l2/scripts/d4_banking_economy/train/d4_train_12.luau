manifest {
    apiVersion = 2,
    name = "Strict Bank Fetcher",
    version = "1.0",
    author = "VaultLogistics",
    description = "Acquire an item strictly from bank storage with configurable walk permissions.",
    category = "Banking",
    tags = { "acquire", "bank", "logistics" },
    settings = {
        item = { type = "string", default = "Lobster", label = "Bank item" },
        qty = { type = "number", default = 12, min = 1, max = 28, label = "Quantity" },
        allowTeleports = { type = "boolean", default = true, label = "Allow teleports", group = "Routing" },
        allowBankFetch = { type = "boolean", default = true, label = "Allow bank fetch", group = "Routing" },
    },
    capabilities = {},
}

local statusLine = "Pending"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local item = api.settings.str("item", "Lobster")
        local qty = api.settings.num("qty", 12)
        statusLine = "Fetching " .. item
        local res = api.acquire(item, qty, {
            method = "bank",
            allow_teleports = api.settings.bool("allowTeleports", true),
            allow_bank_fetch = api.settings.bool("allowBankFetch", true),
        })
        if res.ok and res.complete then
            statusLine = string.format("Held %d %s (%d trips)", res.held, item, res.trips or 0)
        else
            statusLine = "Refused: " .. (res.reason or res.status)
        end
        api.stop(statusLine)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(16, 20, 30, 0.8)"
        ctx:fillRect(6, 6, 240, 40)
        ctx.fillStyle = "#88d0ff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Bank Fetch: " .. statusLine, 14, 30)
    end,
}
