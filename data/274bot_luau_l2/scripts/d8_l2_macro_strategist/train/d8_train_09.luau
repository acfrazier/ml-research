manifest {
    apiVersion = 2,
    name = "Multi-Skill Balanced Account Builder",
    version = "1.0.0",
    author = "account-builder",
    description = "Selects the lowest skill below the floor and dispatches Gatherer or Combat to level it.",
    category = "Strategist",
    tags = { "l2", "account-builder", "multi-skill", "planner" },
    settings = {
        skillFloor = { type = "number", default = 70, min = 10, max = 99, label = "Target skill floor" },
    },
    capabilities = {},
}

local LADDER = { "Woodcutting", "Mining", "Fishing", "Attack" }
local levels: { { name: string, lvl: number } } = {}
local chosenSkill = "none"
local phase = "EVAL"

return {
    tick = function(api: Api)
        local floor = api.settings.num("skillFloor", 70)
        levels = {}
        local lowestName: string? = nil
        local lowestLvl = 999

        for _, sk in ipairs(LADDER) do
            local s = api.stat(sk)
            local lvl = if s ~= nil then s.base else 1
            table.insert(levels, { name = sk, lvl = lvl })
            if lvl < floor and lvl < lowestLvl then
                lowestLvl = lvl
                lowestName = sk
            end
        end

        if lowestName == nil then
            phase = "ALL_MET"
            api.stop("All ladder skills reached floor " .. tostring(floor))
        end

        chosenSkill = lowestName :: string
        phase = "CHECK_FOOD"
        local plan = api.can_acquire("Lobster", 4, { method = "auto" })
        api.log("Builder picked", chosenSkill, "L" .. tostring(lowestLvl), "foodPlan=" .. tostring(plan.ok))

        if chosenSkill == "Attack" then
            phase = "TRAIN_COMBAT"
            api.combat.fight({ target = { npc = "Cow" }, style = "melee", meleeMode = "accurate", food = true, budgetTicks = 60 })
        else
            phase = "TRAIN_GATHER"
            api.gather.run({
                skill = chosenSkill :: ("Woodcutting" | "Mining" | "Fishing"),
                disposition = "Bank",
                bank = "Nearest",
                buyTools = true,
            })
        end
        phase = "ROTATED"
        api.stop("Completed training slice for " .. chosenSkill)
    end,
    onPaint = function(ctx: PaintContext)
        local floor = math.max(1, api.settings.num("skillFloor", 70))
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(10, 10, 246, 114)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText("Account Builder -> " .. chosenSkill .. " [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        for i, row in ipairs(levels) do
            local y = 34 + i * 19
            ctx.fillStyle = "#1e293b"
            ctx:fillRect(106, y - 9, 100, 9)
            ctx.fillStyle = if row.lvl >= floor then "#22c55e" else "#f59e0b"
            ctx:fillRect(106, y - 9, math.floor(100 * math.min(1, row.lvl / floor)), 9)
            ctx.fillStyle = "#f1f5f9"
            ctx:fillText(row.name, 18, y)
            ctx:fillText(tostring(row.lvl), 214, y)
        end
    end,
    onStop = function(reason: string)
        api.log("Account Builder stopped:", reason, "chosen=" .. chosenSkill)
    end,
}
