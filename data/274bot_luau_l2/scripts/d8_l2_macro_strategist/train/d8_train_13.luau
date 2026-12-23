manifest {
    apiVersion = 2,
    name = "Route-Aware Restock and Gather Planner",
    version = "1.0.0",
    author = "nav-l2",
    description = "Inspects route hop cost, verifies bank food, and gathers the lower of Mining or Woodcutting.",
    category = "Strategist",
    tags = { "l2", "routing", "gathering", "banking" },
    settings = {
        destX = { type = "number", default = 3227, min = 0, max = 16383, label = "Site X" },
        destZ = { type = "number", default = 3216, min = 0, max = 16383, label = "Site Z" },
    },
    capabilities = {},
}

local phase = "ROUTE_INSPECT"
local routeTicks = 0
local hopCount = 0
local chosen = "Mining"

return {
    tick = function(api: Api)
        local x, z, lvl = api.status.tile()
        if x == nil or z == nil then return end

        phase = "ROUTE_INSPECT"
        api.route.inspect(
            { x = x, z = z, level = lvl or 0 },
            { x = api.settings.num("destX", 3227), z = api.settings.num("destZ", 3216), level = 0 },
            { allow_teleports = true, allow_wilderness = false }
        )
        api.wait()

        local rr = api.route.result()
        if rr ~= nil and rr.ok then
            routeTicks = rr.ticks
            hopCount = #rr.hops
        else
            api.stop("Route inspection failed")
        end

        phase = "RESERVE_CHECK"
        local bankFood = api.bank.count("Shark") or 0
        if bankFood >= 4 then
            api.acquire("Shark", 2, { method = "bank" })
        end

        local mn = api.stat("Mining")
        local wc = api.stat("Woodcutting")
        local mLvl = if mn ~= nil then mn.base else 1
        local wLvl = if wc ~= nil then wc.base else 1
        chosen = if mLvl <= wLvl then "Mining" else "Woodcutting"

        phase = "GATHER_" .. string.upper(chosen)
        api.gather.run({
            skill = chosen :: ("Mining" | "Woodcutting"),
            disposition = "Bank",
            bank = "Nearest",
            allowTeleports = true,
        })
        phase = "COMPLETE"
        api.stop("Route-verified gather finished: " .. chosen)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.9)"
        ctx:fillRect(10, 10, 268, 76)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText("Route Gather Planner [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Route: %.0ft (%d hops) | Skill: %s", routeTicks, hopCount, chosen), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Route Gather Planner stopped:", reason, "hops=" .. tostring(hopCount), "skill=" .. chosen)
    end,
}
