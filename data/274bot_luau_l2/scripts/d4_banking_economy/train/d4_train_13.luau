manifest {
    apiVersion = 2,
    name = "Quest Kit Checklist",
    version = "1.1",
    author = "Quartermaster",
    description = "Verify and acquire a multi-item checklist across bank, shop, craft, and auto methods.",
    category = "Economy",
    tags = { "acquire", "checklist", "planning" },
    settings = {
        allowTeleports = { type = "boolean", default = true, label = "Use teleports" },
        dryRunOnly = { type = "boolean", default = false, label = "Dry-run only (no movement)" },
    },
    capabilities = {},
}

local checklist = {
    { item = "Rope", qty = 1, method = "bank" },
    { item = "Pot", qty = 1, method = "shop" },
    { item = "Bronze bar", qty = 2, method = "craft" },
    { item = "Bucket", qty = 1, method = "auto" },
}

local doneItems = 0
local totalCoins = 0
local totalSteps = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local tp = api.settings.bool("allowTeleports", true)
        local dryOnly = api.settings.bool("dryRunOnly", false)
        for _, entry in ipairs(checklist) do
            local opts = {
                method = entry.method,
                allow_teleports = tp,
                allow_bank_fetch = true,
            }
            local plan = api.can_acquire(entry.item, entry.qty, opts)
            if not plan.ok then
                api.stop("Checklist blocked on " .. entry.item .. ": " .. (plan.reason or plan.status))
            end
            if not dryOnly then
                local got = api.acquire(entry.item, entry.qty, opts)
                totalCoins += got.coins or 0
                totalSteps += got.steps or 0
            end
            doneItems += 1
        end
        api.stop(string.format("Checklist done: %d items, %d steps, %d gp", doneItems, totalSteps, totalCoins))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 26, 22, 0.82)"
        ctx:fillRect(8, 8, 240, 48)
        ctx.fillStyle = "#8ce89a"
        ctx.font = "12px sans-serif"
        ctx:fillText(string.format("Checklist: %d / %d items", doneItems, #checklist), 16, 26)
        ctx.fillStyle = "#ffffff"
        ctx:fillText(string.format("Steps: %d  Coins: %d", totalSteps, totalCoins), 16, 44)
    end,
}
