--!nonstrict
manifest {
    apiVersion = 2,
    name = "Neural Boss Squad Engage",
    version = "1.0.0",
    author = "274bot",
    description = "Stages four accounts on flanks and runs coordinated neural boss combat.",
    category = "Combat",
    tags = { "team", "boss", "neural-combat", "kq" },
    settings = {
        team = { type = "string", default = "alice, bob, carol, dave", label = "Squad roster" },
        policy = { type = "string", default = "pve", label = "Neural policy" },
        maxTicks = { type = "number", default = 120, min = 20, max = 400, label = "Fight ticks" },
    },
    capabilities = {},
}

local FLANK_SPOTS = {
    { x = 3223, z = 3217, level = 0 },
    { x = 3225, z = 3217, level = 0 },
    { x = 3225, z = 3220, level = 0 },
    { x = 3223, z = 3220, level = 0 },
}

local function splitNames(csv: string): { string }
    local out = {}
    for part in string.gmatch(csv, "[^,]+") do
        local name = string.match(part, "^%s*(.-)%s*$")
        if name and name ~= "" then
            table.insert(out, name)
        end
    end
    return out
end

return {
    tick = function(api: Api)
        local roster = splitNames(api.settings.str("team", "alice, bob, carol, dave"))
        if not api.team.join(roster) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team join did not settle")
        end

        if st.isLeader then
            api.team.signal("phase", "engage", { scope = "team", latch = true })
        end

        local spot = FLANK_SPOTS[st.role] or FLANK_SPOTS[1]
        local w = api.walk.to(spot.x, spot.z, spot.level)
        if w.failed then
            api.stop("could not reach boss flank")
        end

        local phase = api.team.get("phase", "team")
        api.log("engaging boss", "role=" .. tostring(st.role), "phase=" .. tostring(phase))
        local fight = api.combat.neural({
            policy = api.settings.str("policy", "pve"),
            stopOnNpcDead = 1160,
            maxTicks = math.floor(api.settings.num("maxTicks", 120)),
            fleeHpPct = 25,
        })

        api.team.signal("kill_report", {
            outcome = fight.outcome,
            ticks = fight.ticks,
            role = st.role,
        }, { scope = "member" })
        api.wait()
        api.stop("boss engage done: " .. fight.outcome)
    end,

    onStop = function(reason: string)
        api.team.leave()
        api.log("boss squad stopped:", reason)
    end,
}
