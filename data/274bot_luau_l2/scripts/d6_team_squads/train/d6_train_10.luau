--!nonstrict
manifest {
    apiVersion = 2,
    name = "2v2 Neural Wildy Spar",
    version = "1.0.0",
    author = "274bot",
    description = "Coordinates a two-account Wilderness PvP squad using the bundled neural pvp policy.",
    category = "Combat",
    tags = { "team", "pvp", "wilderness", "neural-combat" },
    settings = {
        team = { type = "string", default = "alice, bob", label = "Allied duo" },
        temperature = { type = "number", default = 0.8, min = 0.1, max = 2.0, label = "Policy temperature" },
        maxTicks = { type = "number", default = 80, min = 20, max = 300, label = "Round ticks" },
    },
    capabilities = {},
}

local function parseDuo(csv: string): { string }
    local list = {}
    for item in string.gmatch(csv, "[^,]+") do
        local s = string.match(item, "^%s*(.-)%s*$")
        if s and s ~= "" then
            table.insert(list, s)
        end
    end
    return list
end

return {
    tick = function(api: Api)
        local duo = parseDuo(api.settings.str("team", "alice, bob"))
        if not api.team.join(duo) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("failed to read duo state")
        end

        if st.isLeader then
            api.team.signal("arena", { x = 3128, z = 3558, round = 1 }, { scope = "team", latch = true })
        end
        api.team.signal("ready", true, { scope = "member" })
        api.wait()

        local offset = (st.role - 1) * 2
        local w = api.walk.to(3128 + offset, 3558, 0, { allow_wilderness = true })
        if w.failed then
            api.stop("failed to enter arena")
        end

        local res = api.combat.neural({
            policy = "pvp",
            stochastic = true,
            temperature = api.settings.num("temperature", 0.8),
            maxTicks = math.floor(api.settings.num("maxTicks", 80)),
            emergencyHp = 18,
        })

        api.log("2v2 spar ended", "outcome=" .. res.outcome, "ticks=" .. tostring(res.ticks), "phase=" .. tostring(api.team.get("phase", "team")))
        api.team.signal("ready", nil)
        api.wait()
        api.stop("2v2 round complete")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
