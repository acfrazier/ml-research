manifest {
    apiVersion = 2,
    name = "Quest-Ready Supply Checker and Acquirer",
    version = "1.0.0",
    author = "quest-prep",
    description = "Audits Cook's Assistant state and acquires missing quest supplies with feasibility checks.",
    category = "Strategist",
    tags = { "l2", "quests", "acquire", "shop" },
    settings = {
        questName = { type = "string", default = "Cook's Assistant", label = "Target quest" },
        shopKeeper = { type = "string", default = "Shop keeper", label = "Fallback shop keeper" },
    },
    capabilities = {},
}

local ITEMS = { "Pot of flour", "Bucket of milk", "Egg" }
local checklist: { { item: string, held: number, status: string } } = {}
local phase = "QUEST_CHECK"
local stageLabel = "unknown"

return {
    tick = function(api: Api)
        local q = api.settings.str("questName", "Cook's Assistant")
        local tab = api.questStatus(q)
        if tab.ok and tab.status == "complete" then
            api.stop(q .. " is already complete")
        end

        local prog = api.questProgress(q)
        if prog.kind == "done" and prog.value ~= nil and prog.value.row ~= nil then
            local st = prog.value.row.stage
            stageLabel = if st.state == "known" then (st.value or "?") else "unknown"
        end

        checklist = {}
        local keeper = api.settings.str("shopKeeper", "Shop keeper")
        for i, item in ipairs(ITEMS) do
            local have = api.inventory.count(item)
            if have >= 1 then
                table.insert(checklist, { item = item, held = have, status = "READY" })
            else
                phase = "PLAN:" .. item
                local plan = api.can_acquire(item, 1, { method = "auto" })
                if plan.ok and i <= 2 then
                    phase = "ACQUIRE:" .. item
                    local acq = api.acquire(item, 1, { method = "auto" })
                    table.insert(checklist, { item = item, held = acq.held, status = if acq.ok then "ACQUIRED" else "FAILED" })
                else
                    phase = "SHOP:" .. item
                    local bought = api.shop.buy({ keeper = keeper, item = item, quantity = 1 })
                    table.insert(checklist, { item = item, held = bought.held, status = if bought.bought > 0 then "BOUGHT" else "REFUSED" })
                end
            end
        end
        phase = "READY"
        api.stop("Quest supply checklist complete for " .. q)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(10, 10, 268, 102)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#fde047"
        ctx:fillText("Quest Supply Prep (" .. stageLabel .. ")", 18, 28)
        ctx.font = "11px monospace"
        for i, row in ipairs(checklist) do
            ctx.fillStyle = if row.status == "READY" or row.status == "ACQUIRED" or row.status == "BOUGHT" then "#86efac" else "#fca5a5"
            ctx:fillText(string.format("%-15s x%d %s", row.item, row.held, row.status), 18, 34 + i * 18)
        end
    end,
    onStop = function(reason: string)
        api.log("Quest Supply Prep stopped:", reason, "items=" .. tostring(#checklist))
    end,
}
